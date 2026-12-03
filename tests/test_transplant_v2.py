"""v2 must be EXACT at full width with full-rank LoRA: Sentinal logits == donor logits (CPU)."""

import pytest
import torch

pytest.importorskip("transformers")

from sentinal.config import SentinalConfig
from sentinal.transplant.build import build_v2_from_qwen, init_model
from sentinal.transplant.calibrate import collect
from tests.test_transplant import DCFG, tiny_qwen


def tiny_v2(**over) -> SentinalConfig:
    base = dict(
        vocab_size=300,
        d_model=64,
        tie_embeddings=False,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        qkv_bias=True,
        qk_norm=False,
        sliding_window=64,
        global_every=2,
        max_seq_len=256,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        max_loops=2,
        min_loops=2,
        dense_ffn_hidden=128,
        n_experts=4,
        n_shared_experts=0,
        top_k=2,
        expert_hidden=64,
        loop_lora_rank=64,
        rope_theta=10_000.0,
    )
    return SentinalConfig(**{**base, **over})


def test_v2_full_width_full_rank_reproduces_donor():
    donor = tiny_qwen()
    chunks = torch.randint(0, 300, (4, 32))
    stats = collect(donor, chunks, n_samples=64)
    tc = tiny_v2()
    sd, report = build_v2_from_qwen(
        donor.state_dict(), DCFG, stats, list(range(300)), tc, router_scale=0.0
    )
    model = init_model(tc, sd).eval()
    ids = chunks[:1, :24]
    with torch.inference_mode():
        ours = model(ids, n_loops=2)["logits"]
        ref = donor(ids).logits
    assert report["lora_rel_error_mean"] < 1e-4
    torch.testing.assert_close(ours, ref, atol=2e-3, rtol=2e-3)


def test_v2_lower_rank_and_topk_still_run():
    donor = tiny_qwen()
    chunks = torch.randint(0, 300, (4, 32))
    stats = collect(donor, chunks, n_samples=64)
    tc = tiny_v2(d_model=48, loop_lora_rank=8)
    sd, _ = build_v2_from_qwen(donor.state_dict(), DCFG, stats, list(range(300)), tc)
    model = init_model(tc, sd).eval()
    model.set_top_k(1)
    with torch.inference_mode():
        assert torch.isfinite(model(chunks[:1], n_loops=2)["logits"]).all()
