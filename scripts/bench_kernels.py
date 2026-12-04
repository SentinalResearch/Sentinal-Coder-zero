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
