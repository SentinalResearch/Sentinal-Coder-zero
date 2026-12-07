"""Building blocks for the Sentinal model, built on PyTorch primitives.

PyTorch provides RMSNorm and fused attention (scaled_dot_product_attention).
Our own code is only RoPE (Qwen's rotate-half convention) and the block wiring.
Module names match Hugging Face Qwen2 (input_layernorm, self_attn.q_proj, mlp.gate_proj, ...),
so donor layers load into our blocks by name with load_state_dict.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RotaryEmbedding(nn.Module):
    """RoPE, rotate-half convention (Llama/Qwen): dim i is paired with dim i + head_dim/2."""

    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        idx = torch.arange(0, self.head_dim, 2, device=positions.device, dtype=torch.float32)
        inv_freq = 1.0 / (self.theta ** (idx / self.head_dim))  # (head_dim/2,)
        freqs = positions.float()[:, None] * inv_freq[None, :]  # (T, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_dim)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x:  (B, H, T, head_dim); cos/sin: (T, head_dim)."""
    return x * cos[None, None] + rotate_half(x) * sin[None, None]


def attention_mask(T: int, window: int | None, device) -> torch.Tensor | None:
    """Boolean Mask, True = may attend. None means plain causal (fast is_causal path)."""
    if window is None or window >= T:
        return None
    i = torch.arange(T, device=device)
    rel = i[:, None] - i[None, :]  # query position - key position
    return (rel >= 0) & (rel < window)  # causal and within the window.


class GQAttention(nn.Module):
    """Grouped-query attention on top of PyTorch's fused SDPA kernel. Causal.

    Options (all off by default, so a Qwen2 layer loads and matches exactly):
          window      - sliding-window (local) attention over the last `window` tokens
          qk_norm     - RMSNorm on each head's q and k before RoPE (training stability)
          output_gate - per-head gate on the attention output, 2*sigmoid(W x); W starts at 0 -> gate = 1
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        qkv_bias: bool = False,
        window: int | None = None,
        qk_norm: bool = False,
        output_gate: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads, self.head_dim, self.window = (
            n_heads,
            n_kv_heads,
            head_dim,
            window,
        )
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps) if qk_norm else None
        self.k_norm = nn.RMSNorm(head_dim, eps=eps) if qk_norm else None
        self.gate_proj = nn.Linear(d_model, n_heads, bias=False) if output_gate else None
        if self.gate_proj is not None:
            nn.init.zeros_(self.gate_proj.weight)
        self.lora: LoopLoRA | None = None  # set by core layers when loop_lora_rank > 0

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape

        def proj(name: str, layer: nn.Linear, inp: torch.Tensor) -> torch.Tensor:
            y = layer(inp)
            return y if self.lora is None else y + self.lora.delta(name, inp, loop_idx)

        q = proj("q", self.q_proj, x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = proj("k", self.k_proj, x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = proj("v", self.v_proj, x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)

        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        mask = attention_mask(T, self.window, x.device)
        if attn_mask is not None:  # custom mask (e.g. branch trees): True = may attend
            assert self.window is None or self.window >= T, (
                "custom masks don't support sliding window yet"
            )
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=True)
        else:
            mask = attention_mask(T, self.window, x.device)
            if mask is None:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

        if self.gate_proj is not None:
            gate = 2 * torch.sigmoid(self.gate_proj(x))
            out = out * gate.transpose(1, 2).unsqueeze(-1)
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return proj("o", self.o_proj, out)


class SwiGLU(nn.Module):
    """down( silu(gate(x)) *  up(x)). No biases."""

    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LoopLoRA(nn.Module):
    """Per-loop low-rank deltas for an attention block: loop k uses W + B_k A_k (and bias + b_k).

    B starts at zero, so every loop starts on the shared weights. The transplant overwrites
    loop k>0 with an SVD of (donor layer for loop k) - (donor layer for loop 0).
    """

    def __init__(self, n_loops: int, rank: int, d_model: int, q_dim: int, kv_dim: int, bias: bool):
        super().__init__()
        dims = {
            "q": (d_model, q_dim),
            "k": (d_model, kv_dim),
            "v": (d_model, kv_dim),
            "o": (q_dim, d_model),
        }
        self.A = nn.ParameterDict(
            {n: nn.Parameter(torch.randn(n_loops, rank, i) * 0.02) for n, (i, _) in dims.items()}
        )
        self.B = nn.ParameterDict(
            {n: nn.Parameter(torch.zeros(n_loops, o, rank)) for n, (_, o) in dims.items()}
        )
        self.bias = (
            nn.ParameterDict({n: nn.Parameter(torch.zeros(n_loops, dims[n][1])) for n in "qkv"})
            if bias
            else None
        )

    def delta(self, name: str, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        d = F.linear(F.linear(x, self.A[name][loop_idx]), self.B[name][loop_idx])
        if self.bias is not None and name in self.bias:
            d = d + self.bias[name][loop_idx]
        return d


class DecoderBlock(nn.Module):
    """Pre-norm block: x + attn(norm(x)), then x + mlp(norm(x)).
    Used for Sentinal's dense prelude/coda layers; same names as a Qwen2 decoder layer.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        ffn_hidden: int,
        qkv_bias: bool = False,
        eps: float = 1e-6,
        window: int | None = None,
        qk_norm: bool = False,
        output_gate: bool = False,
    ):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d_model, eps=eps)
        self.self_attn = GQAttention(
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            qkv_bias,
            window=window,
            qk_norm=qk_norm,
            output_gate=output_gate,
        )
        self.post_attention_layernorm = nn.RMSNorm(d_model, eps)
        self.mlp = SwiGLU(d_model, ffn_hidden)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask=None
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask=attn_mask)
        return x + self.mlp(self.post_attention_layernorm(x))
