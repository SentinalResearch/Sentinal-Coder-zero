"""GEMV memory speed: our Triton kernel vs PyTorch (cuBLAS), and a small block-size sweep.

python scripts/bench_kernels.py
"""

import torch
from triton.testing import do_bench

from sentinal.kernels.gemv import gemv

PEAK = 448  # GB/s, RTX 5060 Ti

for M, K, what in (
    (8960, 1280, "dense FFN gate (prelude/coda)"),
    (1120, 1280, "one expert's gate"),
):
    W = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    gb = W.numel() * 2 / 1e9
    t_torch = do_bench(lambda: W @ x)  # milliseconds, median of many runs
    print(f"\n{what}: {M}x{K} = {gb * 1000:.1f} MB")
    print(f"  torch     {t_torch * 1000:7.1f} us  {gb / (t_torch / 1000):6.0f} GB/s")
    for bm in (8, 16, 32, 64):
        for bk in (64, 128, 256):
            t = do_bench(lambda: gemv(W, x, BLOCK_M=bm, BLOCK_K=bk))
            print(
                f"  triton {bm:>2}x{bk:<3} {t * 1000:7.1f} us  {gb / (t / 1000):6.0f} GB/s"
                f"  ({100 * gb / (t / 1000) / PEAK:3.0f}% of peak)"
            )


import itertools
import sys

if "--moe" in sys.argv:
    from sentinal.kernels.moe_decode import moe_decode

    E, H, D = 16, 1120, 1280
    sets = [
        tuple(
            torch.randn(*s, device="cuda", dtype=torch.bfloat16) * 0.02
            for s in ((E, H, D), (E, H, D), (E, D, H))
        )
        for _ in range(6)
    ]  # 6 sets > L2 cache
    x = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    for k in (2, 8):
        idx = torch.arange(k, device="cuda")
        w = torch.full((k,), 1.0 / k, device="cuda")
        gb = k * 3 * H * D * 2 / 1e9
        results = []
        for bh, bdi, nw in itertools.product((4, 8, 16, 32), (128, 256, 512), (2, 4, 8)):
            c = dict(BLOCK_H=bh, BLOCK_D_IN=bdi, BLOCK_D=bh, BLOCK_H_IN=bdi, num_warps=nw)
            t = do_bench(lambda: [moe_decode(x, g, u, d, idx, w, **c) for g, u, d in sets]) / len(
                sets
            )
            results.append((gb / (t / 1000), c))
        results.sort(key=lambda r: -r[0])
        print(f"\nMoE k={k}: best 3")
        for gbs, c in results[:3]:
            print(f"  {gbs:5.0f} GB/s ({100 * gbs / PEAK:3.0f}%)  {c}")
