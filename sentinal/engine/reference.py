"""Reference decoder: the model's exact forward, with a KV cache. Plain PyTorch, no tricks.

Source of truth for every faster path: its logits must equal model.forward's.
Supports prefill (T > 1, from empty or after earlier tokens) and decode (T = 1).
Skips the exit gate (fixed loop count) and the MTP head (used later for speculative decoding).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sentinal.engine.cache import KVCache
from sentinal.engine.moe_fast import moe_gather
from sentinal.model.layers import GQAttention, apply_rope
from sentinal.model.sentinal import SentinalModel

CAUSAL = "causal"  # marker: plain causal attention over a chunk starting at position 0


class ReferenceEngine:
    def __init__(
        self,
        model: SentinalModel,
        max_len: int,
        n_loops: int | None = None,
        moe_fast: bool = False,
        triton_moe: bool = False,
    ):
        self.model = model.eval()
        self.cfg = model.cfg
        self.n_loops = n_loops or self.cfg.max_loops
        p = next(model.parameters())
        self.cache = KVCache(self.cfg, max_len, p.device, p.dtype, n_loops=self.n_loops)
        self.layout = self.cache.layout
        self.moe_fast = moe_fast
        self.triton_moe = triton_moe

    def reset(self) -> None:
        self.cache.reset()

    # ---------------------------------------------------------------- attention with cache

    def _qkv(self, attn, x, cos, sin, loop_idx):
        B, T, _ = x.shape

        def proj(name, layer, inp):
            y = layer(inp)
            return y if attn.lora is None else y + attn.lora.delta(name, inp, loop_idx)

        q = proj("q", attn.q_proj, x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = proj("k", attn.k_proj, x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = proj("v", attn.v_proj, x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)

        if attn.q_norm is not None:
            q, k = attn.q_norm(q), attn.k_norm(k)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, proj

    def _out(self, attn, x, out, proj):
        B, T, _ = x.shape
        if attn.gate_proj is not None:
            gate = 2 * torch.sigmoid(attn.gate_proj(x))
            out = out * gate.transpose(1, 2).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(B, T, attn.n_heads * attn.head_dim)

        return proj("o", attn.o_proj, out)

    def _mask(self, T: int, window: int | None, device):
        """Which cached keys each of the T new queries may see. None = all of them."""
        start, end = self.cache.pos, self.cache.pos + T
        if T == 1 and (window is None or end <= window):
            return None  # decode: see everything cached
        if start == 0 and (window is None or window >= T):
            return CAUSAL  # prefill from empty: same path as the model
        q = torch.arange(start, end, device=device)[:, None]
        k = torch.arange(end, device=device)[None, :]
        allowed = k <= q
        if window is not None:
            allowed &= (q - k) < window
        return allowed

    def _attend(self, attn: GQAttention, x, cos, sin, p: int, loop_idx: int):
        q, k, v, proj = self._qkv(attn, x, cos, sin, loop_idx)
        T = x.shape[1]
        self.cache.write(p, k, v)
        K, V = self.cache.read(p, T)
        mask = self._mask(T, attn.window, x.device)
        self._on_attn(p, attn, q, K, mask)
        if mask is CAUSAL:
            out = F.scaled_dot_product_attention(q, K, V, is_causal=True, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, enable_gqa=True)
        return self._out(attn, x, out, proj)

    def _moe(self, moe, x, memory, k):
        if self.moe_fast:
            return moe_gather(moe, x, memory, k, use_triton=self.triton_moe)
        return moe(x, memory, k)

    def _dense(self, block, x, cos, sin, p: int):
        x = x + self._attend_normed(block.input_layernorm, block.self_attn, x, cos, sin, p, 0)
        x = x + self._mlp(block, x)
        self._on_pass(p, x)
        return x

    def _mlp(self, block, x):
        """Dense feed-forward on the residual stream. The graph engine swaps in sparse kernels."""
        return block.mlp(block.post_attention_layernorm(x))

    def _attend_normed(self, norm, attn, x, cos, sin, p: int, loop_idx: int):
        """Attention on norm(x). The graph engine overrides this to fuse norm + projections"""
        return self._attend(attn, norm(x), cos, sin, p, loop_idx)

    # ---------------------------------------------------------------- one forward step
    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids (1, T): the next T tokens. Returns logits (1, T, V). Advances the cache."""
        assert input_ids.shape[0] == 1, "reference engine is batch 1"
        T, start = input_ids.shape[1], self.cache.pos
        positions = torch.arange(start, start + T, device=input_ids.device)
        logits = self._body(input_ids, positions)
        self.cache.advance(T)
        return logits

    def _body(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The model's forward for these tokens at these positions (positions may be a GPU tensor)."""
        m, L = self.model, self.layout
        x = m.embed_tokens(input_ids)
        cos, sin = m.rope(positions, x.dtype)
        for i, block in enumerate(m.prelude):
            x = self._dense(block, x, cos, sin, L.prelude(i))
        memories = [None] * len(m.core.layers)  # routing memory, per token, per layer
        for k in range(self.n_loops):
            x = x + m.core.loop_emb[k]
            for j, layer in enumerate(m.core.layers):
                p = L.core(j, k)
                x = x + self._attend_normed(
                    layer.input_layernorm, layer.attn_for(k), x, cos, sin, p, k
                )
                y, memories[j], probs = self._moe(
                    layer.moe, layer.post_attention_layernorm(x), memories[j], k
                )
                x = x + y
                self._on_moe(p, k, layer.moe, probs, memories[j])
                self._on_pass(p, x)
            self._on_loop_end(k, x)
        for i, block in enumerate(m.coda):
            x = self._dense(block, x, cos, sin, L.coda(i))

        return F.linear(m.norm(x), m.output_weight())

    # ---------------------------------------------------------------- hooks
    # No-ops here. TraceEngine overrides them to record; the forward itself never changes.
    def _on_attn(self, p, attn, q, K, mask):
        pass

    def _on_moe(self, p, k, moe, probs, memory):
        pass

    def _on_pass(self, p, x):
        pass

    def _on_loop_end(self, k, x):
        pass
