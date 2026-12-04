"""Decode with CUDA graphs: record the whole 28-pass decode step once, replay it per token.

A recording needs identical steps (same shapes, same memory), so in the recorded step:
- attention reads the FULL cache and masks positions that aren't filled yet (no growing slice)
- the position lives in a GPU tensor updated before each replay (not a Python int)
- the MoE is the sync-free one (a recording can't contain GPU->CPU stalls)
Prefill (many tokens) uses the normal reference path. Changing top_k needs a new engine.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sentinal.engine.reference import ReferenceEngine


class GraphEngine(ReferenceEngine):
    def __init__(self, model, max_len: int, n_loops: int | None = None, triton_moe: bool = False):
        super().__init__(model, max_len, n_loops, moe_fast=True, triton_moe=triton_moe)
        self.graph = None
        self._static = False

    def _attend(self, attn, x, cos, sin, p: int, loop_idx: int):
        if not self._static:
            return super()._attend(attn, x, cos, sin, p, loop_idx)
        q, k, v, proj = self._qkv(attn, x, cos, sin, loop_idx)
        K, V = self.cache.k[p], self.cache.v[p]  # (1, KV, max_len, hd): fixed shape
        K.index_copy_(2, self._pos_t, k)  # write at the GPU-held position
        V.index_copy_(2, self._pos_t, v)
        valid = self._arange <= self._pos_t  # filled positions only
        if attn.window is not None:
            valid = valid & (self._pos_t - self._arange < attn.window)
        out = F.scaled_dot_product_attention(
            q, K, V, attn_mask=valid.view(1, 1, 1, -1), enable_gqa=True
        )
        return self._out(attn, x, out, proj)

    def _capture(self) -> None:
        dev = self.cache.k.device
        self._ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self._pos_t = torch.full((1,), self.cache.pos, dtype=torch.long, device=dev)
        self._arange = torch.arange(self.cache.max_len, device=dev)
        self._static = True
        for moe in self.model.moe_layers():
            assert not moe.routing_memory, "CUDA graph decode does not support routing memory yet"

        # warm-up on a side stream (required before capture). It writes junk only at the NEXT
        # position, which the first real step overwrites.

        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(3):
                self._logits = self._body(self._ids, self._pos_t)
        torch.cuda.current_stream(dev).wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()  # ← create the empty recording first
        with torch.cuda.graph(self.graph):  # ← then record into it
            self._logits = self._body(self._ids, self._pos_t)
        self._static = False

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] != 1:
            return super().forward(input_ids)  # prefill: normal path
        if self.graph is None:
            self._capture()
        self._ids.copy_(input_ids)
        self._pos_t.fill_(self.cache.pos)
        self.graph.replay()  # the whole step, one launch
        self.cache.advance(1)
        return self._logits.clone()  # copy: the buffer is reused next step
