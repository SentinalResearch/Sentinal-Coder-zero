"""Sync-free MoE for decoding: no Python loop over experts, no .nonzero(), no GPU->CPU stalls.

For a handful of tokens (decode), gather the k chosen experts' weights by index and run them
as one batched computation. Same math as MoE.forward. For prefill (many tokens) gathering would
copy far too much, so the model's own MoE is used there.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

MAX_TOKENS = 4  # above this, fall back to the module (prefill)


def moe_gather(moe, x: torch.Tensor, memory=None, loop_idx: int = 0, use_triton: bool = False):
    "Returns (out, memroy, probs), like Moe.Forward"
    B, T, D = x.shape
    shared = getattr(moe, "shared", None)
    if B * T > MAX_TOKENS or moe.routing_memory:
        return moe(x, memory, loop_idx)
    teal = getattr(moe, "_teal", None)
    sparse = getattr(moe.experts, "_sparsified", False)  # TEAL hooks on forward_one
    if sparse and (teal is None or B * T > 1):
        return moe(x, memory, loop_idx)  # only the module path applies TEAL (a sync is fine here)

    flat = x.reshape(-1, D)  # (N, D)
    logits = moe.router(flat).float() + moe.loop_bias[loop_idx]
    probs = logits.softmax(-1)
    idx = (logits + moe.balance_bias.float()).topk(moe.top_k, -1).indices  # (N, k): same choice
    w = probs.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True) * moe.routed_scale  # (N, k): smae weights

    ex = moe.experts
    if teal is not None and flat.shape[0] == 1 and x.is_cuda:
        from sentinal.kernels.teal_gemv import moe_teal

        out = moe_teal(flat[0], teal.Wgu_t, teal.Wd_t, teal.thr_gu, teal.thr_dn, idx[0], w[0])
        out = out.to(x.dtype).unsqueeze(0)
    elif use_triton and flat.shape[0] == 1 and x.is_cuda:
        from sentinal.kernels.moe_decode import moe_decode

        out = moe_decode(flat[0], ex.gate, ex.up, ex.down, idx[0], w[0]).unsqueeze(0)
    else:
        g = torch.einsum("nd,nkhd->nkh", flat, ex.gate[idx])  # (N, k, hidden)
        u = torch.einsum("nd,nkhd->nkh", flat, ex.up[idx])
        y = torch.einsum("nkh,nkdh->nkd", F.silu(g) * u, ex.down[idx])  # (N, k, D)
        out = (y * w.unsqueeze(-1).to(y.dtype)).sum(1)
    if shared is not None:
        for s in shared:  # always-on experts: no routing, no sync
            out = out + s(flat)
    return out.view(B, T, D), None, probs
