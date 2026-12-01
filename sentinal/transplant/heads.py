"""Attention weights from donor to target: width projection, then identity or KV-head split.

Split mode (donor head_dim 2h -> target h, KV heads x2, same number of query heads):
  RoPE (rotate-half) pairs dim i with dim i + head_dim/2 at frequency theta^(-2i/head_dim).
  For a target head of size h, pair j has frequency theta^(-2j/h) = donor pair 2j: the EVEN donor
  pairs form an exact h-dim RoPE head; the ODD pairs form a second head whose frequencies are off
  by one step (approximate, healed by training).
  Each donor KV group (gs query heads) becomes two target groups of gs/2 query heads.
  Keeping half the dims halves q.k on average, so q is scaled by sqrt(hd/hd') to keep score size.
"""

from __future__ import annotations

import math

import torch


def fold_and_project_in(w: torch.Tensor, norm_w: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """A Linear that reads the residual through an RMSNorm: fold the norm weight, project input to d'."""
    return (w * norm_w[None, :]) @ Q


def project_out(w: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """A Linear that writes into the residual: project its output rows to d'."""
    return Q.T @ w


def rope_halves(hd: int) -> tuple[torch.Tensor, torch.Tensor]:
    half = hd // 2
    even = torch.cat([torch.arange(0, half, 2), torch.arange(0, half, 2) + half])
    return even, even + 1


def map_attention(
    src: dict,
    norm_w: torch.Tensor,
    Q: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    H2: int,
    KV2: int,
    hd2: int,
) -> dict:
    q_w = fold_and_project_in(src["q_w"], norm_w, Q)
    k_w = fold_and_project_in(src["k_w"], norm_w, Q)
    v_w = fold_and_project_in(src["v_w"], norm_w, Q)
    o_w = project_out(src["o_w"], Q)
    q_b, k_b, v_b = src.get("q_b"), src.get("k_b"), src.get("v_b")  # biases don't see the input
    if (H2, KV2, hd2) == (H, KV, hd):
        return {"q_w": q_w, "q_b": q_b, "k_w": k_w, "k_b": k_b, "v_w": v_w, "v_b": v_b, "o_w": o_w}

    assert H2 == H and KV2 == 2 * KV and 2 * hd2 == hd, (
        "supported: identity, or split each KV head in two"
    )
    halves = rope_halves(hd)
    v_halves = (torch.arange(0, hd2), torch.arange(hd2, hd))
    gs, gs2 = H // KV, H2 // KV2
    c = math.sqrt(hd / hd2)
    pick = lambda t, rows: None if t is None else t[rows]
    qw, qb, kw, kb, vw, vb, ocols = [], [], [], [], [], [], []
    for g in range(KV):
        for part in (0, 1):  # new KV head 2g (even pairs), 2g+1 (odd pairs)
            dims, vdims = halves[part], v_halves[part]
            kw.append(k_w[g * hd + dims])
            kb.append(pick(k_b, g * hd + dims))
            vw.append(v_w[g * hd + dims])
            vb.append(pick(v_b, g * hd + dims))
            for i in range(gs2):
                h = g * gs + part * gs2 + i  # donor query head feeding new head (2g+part)*gs2+i
                qw.append(q_w[h * hd + dims] * c)
                qb.append(None if q_b is None else q_b[h * hd + dims] * c)
                ocols.append(h * hd + vdims)
    cat = lambda xs: None if xs[0] is None else torch.cat(xs)
    return {
        "q_w": cat(qw),
        "q_b": cat(qb),
        "k_w": cat(kw),
        "k_b": cat(kb),
        "v_w": cat(vw),
        "v_b": cat(vb),
        "o_w": o_w[:, torch.cat(ocols)],
    }
