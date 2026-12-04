"""Time each part of one decode step on the GPU (no profiler needed), vs its memory minimum.

Each part runs over ALL its layers in one go (e.g. all 28 attention projections), so the weights
don't fit in the GPU's L2 cache. That makes the timing realistic, as in a real decode step.

    python scripts/time_components.py --k 2
"""

import argparse

import torch
import torch.nn.functional as F
from triton.testing import do_bench

from sentinal import paths
from sentinal.engine.graph import GraphEngine
from sentinal.engine.load import load_checkpoint
from sentinal.engine.moe_fast import moe_gather
from sentinal.engine.sampling import GenConfig, generate

PEAK = 448e9  # bytes/s


def us(fn):
    return do_bench(fn, warmup=25, rep=200) * 1000  # ms -> us, median


def nbytes(*mods):
    return sum(p.numel() * p.element_size() for m in mods for p in m.parameters())


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=300, help="tokens already in the cache")
    args = ap.parse_args()

    m = load_checkpoint(args.ckpt)
    m.set_top_k(args.k, rescale=False)
    cfg, dev, dt = m.cfg, "cuda:0", torch.bfloat16
    H, KV, hd, d = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_model

    attns = (
        [b.self_attn for b in m.prelude]
        + [l.attn_for(k) for k in range(cfg.max_loops) for l in m.core.layers]
        + [b.self_attn for b in m.coda]
    )  # 28, execution order
    core = [(l, k) for k in range(cfg.max_loops) for l in m.core.layers]  # 24 MoE passes
    dense = list(m.prelude) + list(m.coda)  # 4 dense FFNs
    norms = (
        [b.input_layernorm for b in dense]
        + [b.post_attention_layernorm for b in dense]
        + [l.input_layernorm for l, _ in core]
        + [l.post_attention_layernorm for l, _ in core]
        + [m.norm]
    )

    x = torch.randn(1, 1, d, device=dev, dtype=dt)
    xo = torch.randn(1, 1, H * hd, device=dev, dtype=dt)
    q = torch.randn(1, H, 1, hd, device=dev, dtype=dt)
    K = torch.randn(1, KV, args.ctx, hd, device=dev, dtype=dt)
    Kfull = torch.randn(1, KV, 512, hd, device=dev, dtype=dt)
    valid = (torch.arange(512, device=dev) < args.ctx).view(1, 1, 1, -1)

    def projections():
        for a in attns:
            a.q_proj(x)
            a.k_proj(x)
            a.v_proj(x)
            a.o_proj(xo)
            if a.gate_proj is not None:
                a.gate_proj(x)

    def attn_flash():  # decode attention as the eager engine does it
        for _ in attns:
            F.scaled_dot_product_attention(q, K, K, enable_gqa=True)

    def attn_masked():  # decode attention as the graph engine does it
        for _ in attns:
            F.scaled_dot_product_attention(q, Kfull, Kfull, attn_mask=valid, enable_gqa=True)

    def mlps():
        for b in dense:
            b.mlp(x)

    def moes():
        for l, k in core:
            moe_gather(l.moe, x, None, k, use_triton=True)

    def head():
        F.linear(x, m.output_weight())

    def all_norms():
        for n in norms:
            n(x)

    expert = 3 * d * cfg.expert_hidden * 2
    rows = [  # name, fn, bytes that must be read
        ("attention projections (28x q,k,v,o,gate)", projections, nbytes(*attns)),
        ("attention, flash (eager engine)", attn_flash, len(attns) * 2 * KV * args.ctx * hd * 2),
        ("attention, masked full cache (graph)", attn_masked, len(attns) * 2 * KV * 512 * hd * 2),
        ("dense FFN (4 prelude/coda blocks)", mlps, nbytes(*[b.mlp for b in dense])),
        (f"MoE, Triton (24 passes, k={args.k})", moes, len(core) * args.k * expert),
        ("LM head (49152 x 1280)", head, m.output_weight().numel() * 2),
        (f"RMSNorms ({len(norms)})", all_norms, nbytes(*norms)),
    ]

    print(
        f"\nk={args.k}, {args.ctx} tokens in cache. Each part over all its layers, per decode step:\n"
    )
    print(f"  {'part':44s} {'measured':>9} {'minimum':>9} {'efficiency':>11}")
    total = 0.0
    for name, fn, b in rows:
        t = us(fn)
        if "flash" not in name:  # the graph engine uses the masked version
            total += t
        print(f"  {name:44s} {t:7.0f}us {b / PEAK * 1e6:7.0f}us {100 * (b / PEAK * 1e6) / t:9.0f}%")

    eng = GraphEngine(m, 512, triton_moe=True)
    prompt = torch.randint(0, cfg.vocab_size, (256,)).tolist()
    generate(eng, prompt, GenConfig(max_new_tokens=8))
    r = generate(eng, prompt, GenConfig(max_new_tokens=128))
    step = 1e6 / r["decode_tok_s"]
    print(f"\n  sum of parts (graph engine)                 {total:7.0f}us")
    print(
        f"  real decode step (Triton + graph)           {step:7.0f}us   ({r['decode_tok_s']} tok/s)"
    )
    print(f"  left over (rope, adds, router, topk, cache writes, embedding)  {step - total:5.0f}us")


if __name__ == "__main__":
    main()
