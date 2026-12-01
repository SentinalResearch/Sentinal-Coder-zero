"""Transplant tests on a tiny random Qwen2 (CPU, no downloads).

1. Width transform is EXACT in identity mode: with a full-rank orthogonal Q, our block on Q^T x
   must equal Q^T (donor block on x).
2. Head split produces the right shapes.
3. A tiny end-to-end transplant builds, loads strictly and runs.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen2Config, Qwen2ForCausalLM

from sentinal.config import QwenDonorConfig, SentinalConfig
from sentinal.model.layers import DecoderBlock, RotaryEmbedding
from sentinal.transplant.build import build_from_qwen, donor_layer, init_model
from sentinal.transplant.calibrate import collect
from sentinal.transplant.heads import fold_and_project_in, map_attention, project_out

DCFG = QwenDonorConfig(
    vocab_size=300,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    rms_norm_eps=1e-6,
    rope_theta=10_000.0,
    max_position_embeddings=256,
    tie_word_embeddings=True,
)


def tiny_qwen(seed: int = 0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=300,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():  # non-trivial norms and biases exercise the folding
        for n, p in model.named_parameters():
            if "norm" in n:
                p.uniform_(0.5, 1.5)
            elif n.endswith("bias"):
                p.normal_(0, 0.1)
    return model


def test_width_transform_is_exact_with_full_rank_q():
    donor = tiny_qwen()
    ids = torch.randint(0, 300, (1, 12))
    with torch.inference_mode():
        hs = donor(ids, output_hidden_states=True).hidden_states
    Q = torch.linalg.qr(torch.randn(64, 64)).Q  # random rotation
    src = donor_layer(donor.state_dict(), 0)
    a = map_attention(src, src["in_norm"], Q, 4, 2, 16, 4, 2, 16)

    blk = DecoderBlock(64, 4, 2, 16, 128, qkv_bias=True, eps=1e-6)
    with torch.no_grad():
        blk.input_layernorm.weight.fill_(1.0)  # scale = 1 at full rank
        blk.post_attention_layernorm.weight.fill_(1.0)
        for name, key in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
            getattr(blk.self_attn, name).weight.copy_(a[key + "_w"])
            getattr(blk.self_attn, name).bias.copy_(a[key + "_b"])
        blk.self_attn.o_proj.weight.copy_(a["o_w"])
        blk.mlp.gate_proj.weight.copy_(fold_and_project_in(src["gate"], src["mid_norm"], Q))
        blk.mlp.up_proj.weight.copy_(fold_and_project_in(src["up"], src["mid_norm"], Q))
        blk.mlp.down_proj.weight.copy_(project_out(src["down"], Q))
    cos, sin = RotaryEmbedding(16, 10_000.0)(torch.arange(12), torch.float32)
    with torch.inference_mode():
        out = blk(hs[0] @ Q, cos, sin)
    torch.testing.assert_close(out, hs[1] @ Q, atol=1e-4, rtol=1e-4)


def test_head_split_shapes():
    src = donor_layer(tiny_qwen().state_dict(), 0)
    a = map_attention(src, src["in_norm"], torch.eye(64)[:, :32], 4, 2, 16, 4, 4, 8)
    assert a["q_w"].shape == (4 * 8, 32) and a["k_w"].shape == (4 * 8, 32)
    assert a["v_w"].shape == (4 * 8, 32) and a["o_w"].shape == (32, 4 * 8)
    assert a["q_b"].shape == (32,) and a["k_b"].shape == (32,)


def test_tiny_end_to_end_transplant():
    donor = tiny_qwen()
    chunks = torch.randint(0, 300, (4, 32))
    stats = collect(donor, chunks, n_samples=64)
    tc = SentinalConfig(
        vocab_size=300,
        d_model=32,
        n_heads=4,
        n_kv_heads=4,
        head_dim=8,
        qkv_bias=True,
        qk_norm=False,
        sliding_window=64,
        global_every=2,
        max_seq_len=256,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=2,
        dense_ffn_hidden=64,
        n_experts=6,
        n_shared_experts=1,
        top_k=2,
        expert_hidden=32,
        rope_theta=10_000.0,
    )
    sd, report = build_from_qwen(donor.state_dict(), DCFG, stats, list(range(300)), tc)
    model = init_model(tc, sd)
    with torch.inference_mode():
        out = model(chunks[:1], n_loops=2)
    assert torch.isfinite(out["logits"]).all()
    assert 0 < report["pca_energy_retained"] <= 1
