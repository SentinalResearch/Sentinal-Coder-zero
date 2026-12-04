"""MoE decode kernels: run the k chosen experts for ONE token, reading their weights in place.

The expert numbers stay on the GPU: each program loads its expert id and offsets its pointers by
id * expert_stride, so no weights are copied and nothing waits for the CPU.
  kernel 1 (gate_up): act[s] = silu(G[e_s] @ x) * (U[e_s] @ x)        grid: (k, hidden / BLOCK_H)
  kernel 2 (down):    part[s] = w_s * (Dn[e_s] @ act[s])              grid: (k, d_model / BLOCK_D)
  out = part.sum(0)   (k rows of d_model: tiny)
"""

import torch
import triton
import triton.language as tl

# best launch settings per number of experts; fill in from scripts/bench_kernels.py --moe
CONFIGS = {
    2: dict(BLOCK_H=16, BLOCK_D_IN=128, BLOCK_D=16, BLOCK_H_IN=128, num_warps=8),
    8: dict(BLOCK_H=16, BLOCK_D_IN=128, BLOCK_D=16, BLOCK_H_IN=128, num_warps=8),
}


@triton.jit
def gate_up_kernel(x, G, U, idx, act, D, H, s_e, s_h, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr):
    s = tl.program_id(0)  # which chosen expert (slot)
    hb = tl.program_id(1)  # which block of hidden rows
    e = tl.load(idx + s).to(tl.int64)  # expert id, read on the GPU
    rows = hb * BLOCK_H + tl.arange(0, BLOCK_H)

    acc_g = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        m = (rows[:, None] < H) & (cols[None, :] < D)
        off = e * s_e + rows[:, None] * s_h + cols[None, :]  # expert e's rows, in place
        xv = tl.load(x + cols, mask=cols < D, other=0.0).to(tl.float32)[None, :]
        acc_g += tl.sum(tl.load(G + off, mask=m, other=0.0).to(tl.float32) * xv, axis=1)
        acc_u += tl.sum(tl.load(U + off, mask=m, other=0.0).to(tl.float32) * xv, axis=1)
    a = acc_g * tl.sigmoid(acc_g) * acc_u
    tl.store(act + s * H + rows, a, mask=rows < H)


@triton.jit
def down_kernel(
    act, Dn, idx, w, part, D, H, s_e, s_d, BLOCK_D: tl.constexpr, BLOCK_H: tl.constexpr
):
    s = tl.program_id(0)
    db = tl.program_id(1)
    e = tl.load(idx + s).to(tl.int64)
    ws = tl.load(w + s).to(tl.float32)
    rows = db * BLOCK_D + tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        m = (rows[:, None] < D) & (cols[None, :] < H)
        wd = tl.load(Dn + e * s_e + rows[:, None] * s_d + cols[None, :], mask=m, other=0.0)
        a = tl.load(act + s * H + cols, mask=cols < H, other=0.0)
        acc += tl.sum(wd.to(tl.float32) * a[None, :], axis=1)
    tl.store(part + s * D + rows, ws * acc, mask=rows < D)


def moe_decode(x, gate, up, down, idx, w, **override):
    """x (D,), gate/up (E, H, D), down (E, D, H), idx (k,) expert ids, w (k,) weights -> (D,)."""
    assert gate.stride(2) == 1 and up.stride() == gate.stride() and down.stride(2) == 1
    k, (E, H, D) = idx.numel(), gate.shape
    c = {**CONFIGS.get(k, CONFIGS[8]), **override}
    act = torch.empty((k, H), device=x.device, dtype=torch.float32)
    part = torch.empty((k, D), device=x.device, dtype=torch.float32)
    gate_up_kernel[(k, triton.cdiv(H, c["BLOCK_H"]))](
        x,
        gate,
        up,
        idx,
        act,
        D,
        H,
        gate.stride(0),
        gate.stride(1),
        BLOCK_H=c["BLOCK_H"],
        BLOCK_D=c["BLOCK_D_IN"],
        num_warps=c["num_warps"],
    )
    down_kernel[(k, triton.cdiv(D, c["BLOCK_D"]))](
        act,
        down,
        idx,
        w,
        part,
        D,
        H,
        down.stride(0),
        down.stride(1),
        BLOCK_D=c["BLOCK_D"],
        BLOCK_H=c["BLOCK_H_IN"],
        num_warps=c["num_warps"],
    )
    return part.sum(0).to(x.dtype)
