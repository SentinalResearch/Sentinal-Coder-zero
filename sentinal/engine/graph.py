"""Decode with CUDA graphs: record the whole 28-pass decode step once, replay it per token.

A recording needs identical steps (same shapes, same memory), so in the recorded step:
- attention reads the FULL cache and masks positions that aren't filled yet (no growing slice)
- the position lives in a GPU tensor updated before each replay (not a Python int)
- the MoE is the sync-free one (a recording can't contain GPU->CPU stalls)
Prefill (many tokens) uses the normal reference path. Changing top_k needs a new engine.
"""

from __future__ import annotations

import torch

from sentinal.engine.reference import ReferenceEngine
from sentinal.kernels.attn_decode import attn_decode
from sentinal.kernels.norm_gemv import norm_gemv
from sentinal.kernels.teal_gemv import dense_mlp_teal, qkv_teal
from sentinal.model.layers import apply_rope
from sentinal.sparse.teal_install import install


class GraphEngine(ReferenceEngine):
    def __init__(self, model, max_len: int, n_loops: int | None = None, triton_moe: bool = False):
        super().__init__(model, max_len, n_loops, moe_fast=True, triton_moe=triton_moe)
        self.graph = None
        self._static = False
        self._fused = {}
        sp = getattr(model, "_sparsifier", None)  # set by sparse.teal.maybe_apply
        if sp is not None:
            assert sp.levels.get("neurons", 0) == 0, "CUDA graph decode has no 'neurons' kernel"
            self.teal = install(model, sp)  # sparse weight layout + kernels; idempotent
        else:
            self.teal = []
        for attn in self._attentions():
            if not hasattr(attn, "_teal"):
                self._fuse(attn)

    def _attentions(self):
        m = self.model
        yield from (b.self_attn for b in m.prelude)
        for layer in m.core.layers:
            yield layer.self_attn
            if layer.self_attn_extra is not None:
                yield from layer.self_attn_extra
        yield from (b.self_attn for b in m.coda)

    @torch.no_grad()
    def _fuse(self, attn):
        """Stack q, k, v (and gate) into one matrix. The modules' weights become views of it,
        so nothing is stored twice and the model itself still works unchanged."""
        assert attn.lora is None, "fused projection does not support LoRA"
        lins = [attn.q_proj, attn.k_proj, attn.v_proj] + (
            [attn.gate_proj] if attn.gate_proj is not None else []
        )
        W = torch.cat([l.weight for l in lins]).contiguous()
        splits = [l.out_features for l in lins]
        b = None
        if attn.q_proj.bias is not None:
            b = torch.cat(
                [
                    l.bias
                    if l.bias is not None
                    else torch.zeros(l.out_features, device=W.device, dtype=W.dtype)
                    for l in lins
                ]
            ).contiguous()
        start = 0
        for l, n in zip(lins, splits):
            l.weight.data = W[start : start + n]
            if l.bias is not None:
                l.bias.data = b[start : start + n]
            start += n
        self._fused[id(attn)] = (W, b, splits)

    def _attend_normed(self, norm, attn, x, cos, sin, p: int, loop_idx: int):
        if not self._static:
            return super()._attend_normed(norm, attn, x, cos, sin, p, loop_idx)
        H, KV, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
        t = getattr(attn, "_teal", None)
        if t is not None:  # TEAL: norm + threshold + q,k,v,gate, skipping small inputs' weights
            y = qkv_teal(x, norm, t.Wt, t.thr, t.bias).to(x.dtype)
            splits = t.splits
        else:
            W, b, splits = self._fused[id(attn)]
            eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
            y = norm_gemv(x.view(-1), norm.weight, eps, W, b)  # norm + q,k,v,gate: 1 launch
        parts = y.split(splits)
        q = parts[0].view(1, 1, H, hd).transpose(1, 2)
        k = parts[1].view(1, 1, KV, hd).transpose(1, 2)
        v = parts[2].view(1, 1, KV, hd).transpose(1, 2)

        if attn.q_norm is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        self.cache.k[p].index_copy_(2, self._pos_t, k)
        self.cache.v[p].index_copy_(2, self._pos_t, v)
        out = attn_decode(
            q.reshape(H, hd), self.cache.k[p, 0], self.cache.v[p, 0], self._pos_t, attn.window or 0
        )  # (H, hd), filled part only
        if attn.gate_proj is not None:
            out = out * (2 * torch.sigmoid(parts[3])).unsqueeze(-1)
        return attn.o_proj(out.reshape(1, 1, H * hd))

    def _mlp(self, block, x):
        t = getattr(block.mlp, "_teal", None)
        if not self._static or t is None:
            return super()._mlp(block, x)
        y = dense_mlp_teal(x, block.post_attention_layernorm, t.Wgu_t, t.Wd_t, t.thr_gu, t.thr_dn)
        return y.to(x.dtype).view_as(x)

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
