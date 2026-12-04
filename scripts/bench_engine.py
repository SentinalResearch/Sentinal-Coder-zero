"""Decode speed of Coder-0 through the engine, vs the memory-bandwidth ceiling.

python scripts/bench_engine.py
"""

import argparse

import torch

from sentinal import paths
from sentinal.engine.graph import GraphEngine
from sentinal.engine.load import load_checkpoint
from sentinal.engine.reference import ReferenceEngine
from sentinal.engine.sampling import GenConfig, generate

BANDWIDTH_GBS = 448  # RTX 5060 Ti


def bytes_per_token(model, k: int) -> float:
    """Weights read once per token: everything except embeddings, with k experts per loop per layer."""
    cfg = model.cfg
    total = (
        model.num_params(exclude_extras=True) - cfg.vocab_size * cfg.d_model
    )  # embedding: one row
    expert = 3 * cfg.d_model * cfg.expert_hidden
    unused = cfg.n_core * (cfg.n_experts - cfg.max_loops * k) * expert  # experts never read
    return 2 * (total - unused)  # bf16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--new", type=int, default=128)
    args = ap.parse_args()

    model = load_checkpoint(args.ckpt)
    prompt = torch.randint(0, model.cfg.vocab_size, (args.prompt_len,)).tolist()
    gc = GenConfig(max_new_tokens=args.new)  # no stop tokens: always full length
    L = args.prompt_len + args.new + 8  # cache size: prompt + new tokens + slack
    engines = (
        ("reference", lambda: ReferenceEngine(model, L, moe_fast=False)),
        ("sync-free MoE", lambda: ReferenceEngine(model, L, moe_fast=True)),
        ("CUDA graph", lambda: GraphEngine(model, L)),
        ("Triton MoE", lambda: ReferenceEngine(model, L, moe_fast=True, triton_moe=True)),
        ("Triton + graph", lambda: GraphEngine(model, L, triton_moe=True)),
    )
    print(f"{'mode':16s} {'k':>2} {'TTFT ms':>8} {'tok/s':>7} {'ceiling':>8} {'% of ceiling':>13}")
    for k in (8, 2):
        model.set_top_k(k, rescale=False)
        ceiling = BANDWIDTH_GBS * 1e9 / bytes_per_token(model, k)
        for name, make in engines:
            eng = make()  # new engine per k: graphs bake in top_k
            generate(eng, prompt, GenConfig(max_new_tokens=8))  # warm-up (+ graph recording)
            r = generate(eng, prompt, gc)
            print(
                f"{name:16s} {k:>2} {r['ttft_ms']:>8} {r['decode_tok_s']:>7} {ceiling:>8.0f}"
                f" {100 * r['decode_tok_s'] / ceiling:>12.0f}%"
            )
            del eng
            torch.cuda.empty_cache()
    model.set_top_k(model.cfg.top_k, rescale=False)


if __name__ == "__main__":
    main()
