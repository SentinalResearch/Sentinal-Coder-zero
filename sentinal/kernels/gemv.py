"""Warm-up kernel: y = W @ x for one vector (what decoding does all the time)."""

import torch
import triton
import triton.language as tl


@triton.jit
def gemv_kernel(W, x, y, M, K, stride_m, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)  # which block of rows am I?
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)  # my row numbers, e.g. 16..31
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)  # running sums, in fp32
    for k0 in range(0, K, BLOCK_K):  # walk along the row in chunks
        cols = k0 + tl.arange(0, BLOCK_K)  # a BLOCK_M × BLOCK_K tile
        tile = tl.load(
            W + rows[:, None] * stride_m + cols[None, :],
            mask=(rows[:, None] < M) & (cols[None, :] < K),
            other=0.0,
        )  # the matching piece of x
        xv = tl.load(x + cols, mask=cols < K, other=0.0)
        acc += tl.sum(tile.to(tl.float32) * xv.to(tl.float32)[None, :], axis=1)
    tl.store(y + rows, acc.to(y.dtype.element_ty), mask=rows < M)


def gemv(W: torch.Tensor, x: torch.Tensor, BLOCK_M: int = 16, BLOCK_K: int = 128) -> torch.Tensor:
    assert W.is_cuda and W.stride(1) == 1 and x.is_contiguous()
    M, K = W.shape
    y = torch.empty(M, device=W.device, dtype=W.dtype)
    grid = (triton.cdiv(M, BLOCK_M),)  # one program per block of rows
    gemv_kernel[grid](W, x, y, M, K, W.stride(0), BLOCK_M, BLOCK_K)
    return y
