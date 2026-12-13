"""Decode attention for ONE query token, reading only the filled part of the KV cache.

Flash-decoding: the cache is split into chunks; each program takes one KV head and one chunk,
computes attention for the query heads that share that KV head (GQA) with a running softmax,
and writes a partial result. A second kernel merges the chunks. The current position is read
from GPU memory, so the launch shape never changes and the kernels can live in a CUDA graph.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def attn_partial_kernel(
    Q,
    K,
    V,
    POS,
    O,
    M,
    LS,
    sm_scale,
    window,
    s_kh,
    s_kn,
    n_splits,
    G: tl.constexpr,
    GP: tl.constexpr,
    HD: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PREC: tl.constexpr,
):
    kvh = tl.program_id(0)  # which KV head
    sp = tl.program_id(1)  # which chunk of the cache
    end = tl.load(POS) + 1  # keys 0..pos are filled
    lo = tl.where(window > 0, tl.maximum(end - window, 0), 0)
    g = tl.arange(0, GP)
    d = tl.arange(0, HD)
    qh = kvh * G + g  # the query heads sharing this KV head
    q = tl.load(Q + qh[:, None] * HD + d[None, :], mask=g[:, None] < G, other=0.0)
    m_i = tl.full((GP,), float("-inf"), dtype=tl.float32)  # running max
    l_i = tl.zeros((GP,), dtype=tl.float32)  # running sum of exp
    acc = tl.zeros((GP, HD), dtype=tl.float32)  # running weighted sum of values
    # only walk the part of this chunk that is filled and inside the window; an empty chunk
    # skips the loop and keeps m = -inf, l = 0, acc = 0 (what the combine kernel expects)
    lo_c = sp * CHUNK + tl.maximum(lo - sp * CHUNK, 0) // BLOCK_N * BLOCK_N
    hi_c = tl.minimum((sp + 1) * CHUNK, end)
    for n0 in range(lo_c, hi_c, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        ok = (n < end) & (n >= lo)
        k = tl.load(K + kvh * s_kh + n[:, None] * s_kn + d[None, :], mask=ok[:, None], other=0.0)
        v = tl.load(V + kvh * s_kh + n[:, None] * s_kn + d[None, :], mask=ok[:, None], other=0.0)
        s = (
            tl.dot(q, tl.trans(k), input_precision=PREC).to(tl.float32) * sm_scale
        )  # (GP, BLOCK_N) Scores
        s = tl.where(ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # a fully empty block stays empty
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=PREC).to(tl.float32)
        m_i = m_new
    row = qh * n_splits + sp
    tl.store(O + row[:, None] * HD + d[None, :], acc, mask=g[:, None] < G)
    tl.store(M + row, m_i, mask=g < G)
    tl.store(LS + row, l_i, mask=g < G)


@triton.jit
def attn_combine_kernel(O, M, LS, OUT, n_splits, HD: tl.constexpr, SP: tl.constexpr):
    h = tl.program_id(0)
    s = tl.arange(0, SP)
    d = tl.arange(0, HD)
    ok = s < n_splits
    m = tl.load(M + h * n_splits + s, mask=ok, other=float("-inf"))
    l = tl.load(LS + h * n_splits + s, mask=ok, other=0.0)
    w = tl.exp(m - tl.max(m, 0))  # empty chunks: exp(-inf) = 0
    o = tl.load(O + (h * n_splits + s)[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0)
    out = tl.sum(w[:, None] * o, 0) / tl.sum(w * l, 0)
    tl.store(OUT + h * HD + d, out.to(OUT.dtype.element_ty))


def attn_decode(q, K, V, pos, window: int = 0, CHUNK: int = 256, BLOCK_N: int = 32):
    """q (H, hd); K, V (KV, max_len, hd) one pass's cache; pos: 1-element int tensor on the GPU
    (index of the current token, already written). Returns (H, hd)."""
    H, HD = q.shape
    KV, L, _ = K.shape
    G = H // KV
    n_splits = triton.cdiv(L, CHUNK)  # fixed by max_len: graph-safe
    O = torch.empty((H, n_splits, HD), device=q.device, dtype=torch.float32)
    M = torch.empty((H, n_splits), device=q.device, dtype=torch.float32)
    LS = torch.empty((H, n_splits), device=q.device, dtype=torch.float32)
    out = torch.empty((H, HD), device=q.device, dtype=q.dtype)
    attn_partial_kernel[(KV, n_splits)](
        q,
        K,
        V,
        pos,
        O,
        M,
        LS,
        1.0 / math.sqrt(HD),
        window,
        K.stride(0),
        K.stride(1),
        n_splits,
        G=G,
        GP=max(16, triton.next_power_of_2(G)),
        HD=HD,
        CHUNK=CHUNK,
        BLOCK_N=BLOCK_N,
        PREC="ieee" if q.dtype == torch.float32 else "tf32",
    )
    attn_combine_kernel[(H,)](O, M, LS, out, n_splits, HD=HD, SP=triton.next_power_of_2(n_splits))
    return out
