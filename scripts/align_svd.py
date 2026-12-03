"""Does aligning layer symmetries shrink the loop-sharing deltas?

For each core pair (donor 2+j, 14+j), re-express layer B in layer A's ordering/basis using only
function-preserving moves, then compare the low-rank error of the delta before vs after.
Moves (all leave layer B's output exactly unchanged):
  1. swap KV groups (with their query heads)
  2. reorder query heads inside each group (q rows + o columns move together)
  3. rotate each group's value space: v -> R v, o -> o R^T   (orthogonal Procrustes)
  4. rotate each RoPE pair plane by the same 2D rotation in k and every q head of the group
Errors are reported relative to ||W_B||, so before/after are comparable.
Run:  python scripts/align_svd.py
"""

import itertools
import math

import torch

from sentinal import paths
from sentinal.config import QwenDonorConfig
from sentinal.io.weights import iter_tensors
from sentinal.transplant.build import donor_layer
from sentinal.transplant.calibrate import CalibStats
from sentinal.transplant.heads import map_attention
from sentinal.transplant.width_pca import combined_cov, norm_scale, pca_basis

DONOR, WIDTH, RANKS = "Qwen2.5-Coder-1.5B", 1280, (64, 128, 256)


def split(W: dict, H: int, KV: int, hd: int) -> dict:
    d = W["q_w"].shape[1]
    return {
        "q": W["q_w"].reshape(H, hd, d).clone(),
        "k": W["k_w"].reshape(KV, hd, d).clone(),
        "v": W["v_w"].reshape(KV, hd, d).clone(),
        "o": W["o_w"].reshape(d, H, hd).permute(1, 0, 2).clone(),  # (H, d, hd)
        "qb": W["q_b"].reshape(H, hd).clone(),
        "kb": W["k_b"].reshape(KV, hd).clone(),
        "vb": W["v_b"].reshape(KV, hd).clone(),
    }


def join(P: dict) -> dict:
    H, d, hd = P["o"].shape
    return {
        "q_w": P["q"].reshape(-1, d),
        "k_w": P["k"].reshape(-1, d),
        "v_w": P["v"].reshape(-1, d),
        "o_w": P["o"].permute(1, 0, 2).reshape(d, H * hd),
        "q_b": P["qb"].reshape(-1),
        "k_b": P["kb"].reshape(-1),
        "v_b": P["vb"].reshape(-1),
    }


def dist(a: dict, c: dict) -> float:
    return sum((a[k] - c[k]).pow(2).sum().item() for k in ("q", "k", "v", "o"))


def align(A: dict, B: dict, H: int, KV: int, hd: int) -> dict:
    """Return B re-expressed (same function) to be as close as possible to A."""
    gs, half = H // KV, hd // 2
    a, b = split(A, H, KV, hd), split(B, H, KV, hd)
    best, best_cost = None, math.inf
    for gperm in itertools.permutations(range(KV)):  # 1) KV group order
        c = {k: v.clone() for k, v in b.items()}
        hperm = [g * gs + i for g in gperm for i in range(gs)]
        for k in ("q", "o", "qb"):
            c[k] = c[k][hperm]
        for k in ("k", "v", "kb", "vb"):
            c[k] = c[k][list(gperm)]
        for g in range(KV):
            heads = list(range(g * gs, (g + 1) * gs))
            cost = torch.tensor(
                [
                    [
                        (
                            (a["q"][i] - c["q"][j]).pow(2).sum()
                            + (a["o"][i] - c["o"][j]).pow(2).sum()
                        ).item()
                        for j in heads
                    ]
                    for i in heads
                ]
            )
            perm = min(
                itertools.permutations(range(gs)),  # 2) head order in group
                key=lambda p: sum(cost[i, p[i]].item() for i in range(gs)),
            )
            idx = [heads[p] for p in perm]
            for k in ("q", "o", "qb"):
                c[k][heads] = c[k][idx].clone()

            M = c["v"][g] @ a["v"][g].T + sum(c["o"][h].T @ a["o"][h] for h in heads)
            U, _, Vh = torch.linalg.svd(M)  # 3) value-space rotation
            R = (U @ Vh).T
            c["v"][g], c["vb"][g] = R @ c["v"][g], R @ c["vb"][g]
            for h in heads:
                c["o"][h] = c["o"][h] @ R.T

            for p in range(half):  # 4) RoPE pair rotations
                rows = [p, p + half]
                xb = torch.cat([c["k"][g][rows]] + [c["q"][h][rows] for h in heads], dim=1)
                xa = torch.cat([a["k"][g][rows]] + [a["q"][h][rows] for h in heads], dim=1)
                N = xb @ xa.T
                phi = math.atan2((N[1, 0] - N[0, 1]).item(), (N[0, 0] + N[1, 1]).item())
                G = torch.tensor([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
                c["k"][g][rows], c["kb"][g][rows] = G @ c["k"][g][rows], G @ c["kb"][g][rows]
                for h in heads:
                    c["q"][h][rows], c["qb"][h][rows] = G @ c["q"][h][rows], G @ c["qb"][h][rows]
        total = dist(a, c)
        if total < best_cost:
            best, best_cost = c, total
    return join(best)


def errors(A: dict, B: dict) -> dict:
    out = {"delta/W": [], **{r: [] for r in RANKS}}
    for n in ("q", "k", "v", "o"):
        delta, w = B[n + "_w"] - A[n + "_w"], B[n + "_w"].norm().item()
        S = torch.linalg.svdvals(delta)
        out["delta/W"].append(delta.norm().item() / w)
        for r in RANKS:
            out[r].append(S[r:].pow(2).sum().sqrt().item() / w)  # rank-r residual / ||W_B||
    return out


def main() -> None:
    dc = QwenDonorConfig.from_hf(paths.donor(DONOR))
    H, KV, hd = dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim
    stats = CalibStats.load(paths.TRANSPLANT / DONOR / "calib_stats.pt")
    sd = dict(iter_tensors(paths.donor(DONOR), dtype=torch.float32))
    Q, _ = pca_basis(combined_cov(stats), WIDTH)

    def mapped(l: int, ratio: float = 1.0) -> dict:
        src = donor_layer(sd, l)
        m = map_attention(src, src["in_norm"], Q, H, KV, hd, H, KV, hd)
        for n in ("q", "k", "v"):  # input-norm scale ratio, as in build_v2
            m[n + "_w"] = m[n + "_w"] * ratio
        return m

    acc = {"raw": [], "aligned": []}
    for j in range(12):
        la, lb = 2 + j, 14 + j
        A = mapped(la)
        B = mapped(lb, norm_scale(stats.cov_in[lb], Q) / norm_scale(stats.cov_in[la], Q))
        acc["raw"].append(errors(A, B))
        acc["aligned"].append(errors(A, align(A, B, H, KV, hd)))
        print(f"pair ({la:2d},{lb:2d}) done", flush=True)

    for name, rows in acc.items():
        mean = lambda key: sum(sum(r[key]) / len(r[key]) for r in rows) / len(rows)
        print(
            f"{name:8s} |delta|/|W| {mean('delta/W'):.3f} | "
            + " | ".join(f"rank {r} residual/|W| {mean(r):.3f}" for r in RANKS)
        )


if __name__ == "__main__":
    main()
