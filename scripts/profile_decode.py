"""Where does a decode step spend its time? Profiles N decode steps and groups GPU kernels.

python scripts/profile_decode.py              # Triton MoE engine, k=2
python scripts/profile_decode.py --k 8 --graph
"""

import argparse
import time
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

from sentinal import paths
from sentinal.engine.graph import GraphEngine
from sentinal.engine.load import load_checkpoint
from sentinal.engine.reference import ReferenceEngine

GROUPS = [  # first match wins
    ("MoE (our kernels)", ("gate_up_kernel", "down_kernel")),
    ("attention", ("flash", "fmha", "attention", "efficient")),
    (
        "matmul (attn proj, dense FFN, head)",
        ("gemm", "gemv", "cutlass", "sm80", "sm90", "xmma", "cublas"),
    ),
    ("norm / softmax / topk", ("norm", "softmax", "topk", "sort", "reduce")),
]


def group_of(name: str) -> str:
    low = name.lower()
    for g, keys in GROUPS:
        if any(k in low for k in keys):
            return g
    return "other small ops (adds, copies, rope, gather)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--no-torch-profiler", action="store_true")
    args = ap.parse_args()

    model = load_checkpoint(args.ckpt)
    model.set_top_k(args.k, rescale=False)
    L = 512
    eng = (
        GraphEngine(model, L, triton_moe=True)
        if args.graph
        else ReferenceEngine(model, L, moe_fast=True, triton_moe=True)
    )
    dev = eng.cache.k.device
    eng.forward(torch.randint(0, model.cfg.vocab_size, (1, 256), device=dev))  # prefill
    tok = torch.tensor([[42]], device=dev)
    for _ in range(10):  # warm-up / record
        eng.forward(tok)
    torch.cuda.synchronize()

    if args.no_torch_profiler:  # for nsys: just run the steps
        t0 = time.perf_counter()
        for _ in range(args.steps):
            eng.forward(tok)
        torch.cuda.synchronize()
        print(f"{(time.perf_counter() - t0) * 1e6 / args.steps:.0f} us per step")
        return

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for _ in range(args.steps):
            eng.forward(tok)
        torch.cuda.synchronize()
        wall_us = (time.perf_counter() - t0) * 1e6 / args.steps

    per_group, n_kernels = defaultdict(float), 0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
            per_group[group_of(e.name)] += t / args.steps
            n_kernels += 1
    busy = sum(per_group.values())

    print(f"\nk={args.k}  graph={args.graph}  per decode step:")
    print(f"  wall time      {wall_us:8.0f} us   ({1e6 / wall_us:.0f} tok/s)")
    print(f"  GPU busy       {busy:8.0f} us   ({100 * busy / wall_us:.0f}% of wall time)")
    print(f"  GPU idle       {wall_us - busy:8.0f} us   (waiting for Python / launches)")
    print(f"  kernels/step   {n_kernels / args.steps:8.0f}\n")
    for g, t in sorted(per_group.items(), key=lambda kv: -kv[1]):
        print(f"  {g:42s} {t:7.0f} us  {100 * t / busy:4.0f}%")
    print("\nTop 15 kernels:")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))


if __name__ == "__main__":
    main()
