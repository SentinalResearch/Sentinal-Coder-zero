"""TEAL decode GEMV: y = Wt^T @ x, never loading the weight rows whose input is below threshold.

Wt is stored transposed, (K, M) (or (E, K, M) per expert), so input element k owns one contiguous
row Wt[k, :]. When |x_k| < thr that whole row is skipped: masked loads issue no memory traffic,
which is where the speed-up comes from (decode is weight-bandwidth bound).

MODE 0 plain       x used as is
MODE 1 rmsnorm     x -> rmsnorm(x) * norm_w first (the norm is fused, like norm_gemv)
MODE 2 swiglu      x = [g | u] (2K wide) -> silu(g) * u first (fused into the down projection)

The threshold is a GPU tensor and expert ids are read on the GPU, so everything is CUDA-graph
safe. Split-K spreads K over several programs; the wrapper sums the (slots, splits, M) partials.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

PLAIN, RMSNORM, SWIGLU = 0, 1, 2


@triton.jit
def teal_kernel(
    X,
    NW,
    W,
    THR,
    IDX,
    SC,
    OUT,
    K,
    M,
    x_s,
    w_se,
    thr_se,
    eps,
    MODE: tl.constexpr,
    HAS_IDX: tl.constexpr,
    HAS_SC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    K_PER: tl.constexpr,
):
    slot = tl.program_id(0)  # which chosen expert (always 0 for dense layers)
    mb = tl.program_id(1)  # which block of output columns
    sp = tl.program_id(2)  # which slice of K (split-K)
    n_sp = tl.num_programs(2)
    if HAS_IDX:
        e = tl.load(IDX + slot).to(tl.int64)  # expert id, read on the GPU
    else:
        e = slot.to(tl.int64) * 0
    thr = tl.load(THR + e * thr_se).to(tl.float32)
    xb = X + slot * x_s
    if MODE == 1:  # every program recomputes the (tiny) norm statistic itself
        ss = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            c = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(xb + c, mask=c < K, other=0.0).to(tl.float32)
            ss += xv * xv
        rstd = 1.0 / tl.sqrt(tl.sum(ss, 0) / K + eps)
    cols = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    Wb = W + e * w_se
    for k0 in range(sp * K_PER, (sp + 1) * K_PER, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        kin = ks < K
        xv = tl.load(xb + ks, mask=kin, other=0.0).to(tl.float32)
        if MODE == 1:
            xv = xv * rstd * tl.load(NW + ks, mask=kin, other=0.0).to(tl.float32)
        if MODE == 2:
            uv = tl.load(xb + K + ks, mask=kin, other=0.0).to(tl.float32)
            xv = xv * tl.sigmoid(xv) * uv
        keep = kin & (tl.abs(xv) >= thr)  # same rule as Sparsifier: drop |x| < thr
        # rows of dropped inputs are masked out: no memory traffic, no multiply
        tile = tl.load(
            Wb + ks[:, None] * M + cols[None, :],
            mask=keep[:, None] & (cols[None, :] < M),
            other=0.0,
        )
        acc += tl.sum(tile.to(tl.float32) * xv[:, None], axis=0)
    if HAS_SC:
        acc = acc * tl.load(SC + slot).to(tl.float32)  # routing weight
    tl.store(OUT + (slot * n_sp + sp) * M + cols, acc, mask=cols < M)


_SMS: dict = {}


def teal_gemv(
    x,
    Wt,
    thr,
    *,
    mode: int = PLAIN,
    norm_w=None,
    eps: float = 1e-6,
    bias=None,
    idx=None,
    scale=None,
    BLOCK_K: int | None = None,
    BLOCK_M: int | None = None,
    num_warps: int = 4,
):
    """x: (K,) shared by all slots, or (slots, K) (2K wide for SWIGLU).
    Wt: (K, M), or (E, K, M) together with idx (slots,) expert ids.
    thr: float32 GPU tensor, (1,) or (E,) (indexed by expert id).
    scale: (slots,) mixing weights; when given the slots are summed -> (M,).
    Returns fp32: (M,) for dense, (slots, M) for experts without scale."""
    assert Wt.is_cuda and Wt.stride(-1) == 1 and x.stride(-1) == 1
    dev = Wt.device
    K, M = Wt.shape[-2], Wt.shape[-1]
    slots = idx.numel() if idx is not None else 1
    sms = _SMS.setdefault(dev, torch.cuda.get_device_properties(dev).multi_processor_count)
    # tuned on an RTX 5060 Ti with weights larger than L2 (scripts/bench_kernels.py --teal)
    BLOCK_K = BLOCK_K or 128
    BLOCK_M = BLOCK_M or (256 if (M >= 4096 or K >= 4096) else 64)
    mblocks = triton.cdiv(M, BLOCK_M)
    kblocks = triton.cdiv(K, BLOCK_K)
    splits = min(max(1, triton.cdiv(2 * sms, slots * mblocks)), kblocks)  # fill ~2 waves
    k_per = triton.cdiv(kblocks, splits) * BLOCK_K
    splits = triton.cdiv(K, k_per)
    part = torch.empty((slots, splits, M), device=dev, dtype=torch.float32)
    teal_kernel[(slots, mblocks, splits)](
        x,
        norm_w if norm_w is not None else x,
        Wt,
        thr,
        idx if idx is not None else thr,
        scale if scale is not None else thr,
        part,
        K,
        M,
        x.stride(0) if x.dim() == 2 else 0,
        Wt.stride(0) if Wt.dim() == 3 else 0,
        1 if thr.numel() > 1 else 0,
        eps,
        MODE=mode,
        HAS_IDX=idx is not None,
        HAS_SC=scale is not None,
        BLOCK_K=BLOCK_K,
        BLOCK_M=BLOCK_M,
        K_PER=k_per,
        num_warps=num_warps,
    )
    out = part.sum((0, 1)) if scale is not None else part.sum(1)
    if idx is None:
        out = out[0]
    if bias is not None:
        out = out + bias
    return out


# ------------------------------------------------------------------ the three call sites
def moe_teal(x, Wgu_t, Wd_t, thr_gu, thr_dn, idx, w):
    """One token through its k chosen experts. x (D,), Wgu_t (E, D, 2H) = [gate | up] columns,
    Wd_t (E, H, D), thr_* (E,), idx (k,) expert ids, w (k,) mixing weights -> (D,) fp32."""
    gu = teal_gemv(x, Wgu_t, thr_gu, idx=idx)  # (k, 2H); input x shared
    return teal_gemv(gu, Wd_t, thr_dn, mode=SWIGLU, idx=idx, scale=w)  # silu(g)*u fused


def dense_mlp_teal(x, norm, Wgu_t, Wd_t, thr_gu, thr_dn):
    """Dense SwiGLU block on the residual stream x (1, 1, D): norm + gate/up, then silu*mul + down.
    Wgu_t (D, 2F), Wd_t (F, D) -> (D,) fp32."""
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    gu = teal_gemv(x.view(-1), Wgu_t, thr_gu, mode=RMSNORM, norm_w=norm.weight, eps=eps)
    return teal_gemv(gu, Wd_t, thr_dn, mode=SWIGLU)


def qkv_teal(x, norm, Wt, thr, bias=None):
    """Replaces norm_gemv: norm + stacked q, k, v (and gate) projection -> (sum M,) fp32."""
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    return teal_gemv(
        x.view(-1), Wt, thr, mode=RMSNORM, norm_w=norm.weight, eps=eps, bias=bias
    )
