"""RMSNorm fused into a matrix-vector product: y = W @ (rmsnorm(x) * w_norm) + b, one launch.

Used for the attention input: norm + q, k, v and gate projections (stacked into one W) become
a single kernel. Each program recomputes the norm of x itself (x is tiny, 1280 values), so no
separate norm kernel and no extra pass over memory.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def norm_gemv_kernel(
    x,
    wn,
    W,
    b,
    y,
    M,
    K,
    stride_m,
    eps,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    ss = tl.zeros((BLOCK_K,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        xv = tl.load(x + cols, mask=cols < K, other=0.0).to(tl.float32)
        ss += xv * xv  # for the norm
        xw = xv * tl.load(wn + cols, mask=cols < K, other=0.0).to(tl.float32)
        tile = tl.load(
            W + rows[:, None] * stride_m + cols[None, :],
            mask=(rows[:, None] < M) & (cols[None, :] < K),
            other=0.0,
        )
        acc += tl.sum(tile.to(tl.float32) * xw[None, :], axis=1)
    rstd = 1.0 / tl.sqrt(tl.sum(ss, 0) / K + eps)  # norm is  a scalar: apply at the end
    out = acc * rstd
    if HAS_BIAS:
        out += tl.load(b + rows, mask=rows < M, other=0.0).to(tl.float32)
    tl.store(y + rows, out.to(y.dtype.element_ty), mask=rows < M)


def norm_gemv(x, w_norm, eps: float, W, b=None, BLOCK_M: int = 16, BLOCK_K: int = 256):
    """x (K,), w_norm (K,), W (M, K), b (M,) or None -> (M,)."""
    M, K = W.shape
    y = torch.empty(M, device=x.device, dtype=x.dtype)
    norm_gemv_kernel[(triton.cdiv(M, BLOCK_M),)](
        x,
        w_norm,
        W,
        b if b is not None else W,
        y,
        M,
        K,
        W.stride(0),
        eps,
        HAS_BIAS=b is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
    )
    return y
