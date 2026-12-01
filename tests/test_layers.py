"""Unit tests for layers.py: each block checked against its math. CPU, runs in seconds."""

import math

import torch
import torch.nn.functional as F

from sentinal.model.layers import DecoderBlock, GQAttention, RotaryEmbedding, SwiGLU, apply_rope

torch.manual_seed(0)


def test_rope_preserves_vector_length():
    cos, sin = RotaryEmbedding(16, 10_000.0)(torch.arange(7), torch.float32)
    x = torch.randn(1, 2, 7, 16)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_rope_depends_only_on_relative_position():
    rope = RotaryEmbedding(16, 10_000.0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(m: int, n: int) -> torch.Tensor:
        cos, sin = rope(torch.tensor([m, n]), torch.float32)
        return (apply_rope(q, cos[:1], sin[:1]) * apply_rope(k, cos[1:], sin[1:])).sum()

    torch.testing.assert_close(score(5, 2), score(13, 10), atol=1e-4, rtol=1e-4)


def manual_attention(attn: GQAttention, x, cos, sin):
    """Slow, obvious reference: repeat KV heads, causal softmax."""
    B, T, _ = x.shape
    q = attn.q_proj(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    group = attn.n_heads // attn.n_kv_heads
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(attn.head_dim)
    scores = scores.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    return attn.o_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, -1))


def test_gqa_matches_manual_attention():
    attn = GQAttention(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, qkv_bias=True)
    x = torch.randn(2, 6, 32)
    cos, sin = RotaryEmbedding(8, 10_000.0)(torch.arange(6), torch.float32)
    torch.testing.assert_close(
        attn(x, cos, sin), manual_attention(attn, x, cos, sin), atol=1e-5, rtol=1e-5
    )


def test_swiglu_matches_formula():
    mlp = SwiGLU(16, 32)
    x = torch.randn(3, 16)
    torch.testing.assert_close(mlp(x), mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)))


def test_decoder_block_keeps_shape_and_is_causal():
    block = DecoderBlock(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, ffn_hidden=64)
    cos, sin = RotaryEmbedding(8, 10_000.0)(torch.arange(6), torch.float32)
    x = torch.randn(1, 6, 32)
    y = block(x, cos, sin)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, -1] += 1.0  # change only the LAST token
    y2 = block(x2, cos, sin)
    torch.testing.assert_close(y[:, :-1], y2[:, :-1])  # earlier tokens must not see it
