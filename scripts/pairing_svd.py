"""Compare per-loop attention deltas for two sharing schemes, by low-rank SVD error.

cycle    : core j covers donor (2+j, 14+j)      - whole-stack looping (current v2)
sequence : core j covers donor (2+2j, 3+2j)     - each layer repeated in place
Run:  python scripts/pairing_svd.py
"""

import torch

from sentinal import paths
from sentinal.config import QwenDonorConfig
from sentinal.io.weights import iter_tensors
from sentinal.transplant.build import donor_layer
from sentinal.transplant.calibrate import CalibStats
from sentinal.transplant.heads import map_attention
from sentinal.transplant.width_pca import combined_cov, norm_scale, pca_basis

DONOR, WIDTH, RANKS = "Qwen2.5-Coder-1.5B", 1280, (64, 128, 256)


def rel_error(delta: torch.Tensor, r: int) -> float:
    S = torch.linalg.svdvals(delta)
    return (S[r:].pow(2).sum() / S.pow(2).sum()).sqrt().item()  # Frobenius error of best rank-r fit


def main() -> None:
    dc = QwenDonorConfig.from_hf(paths.donor(DONOR))
    stats = CalibStats.load(paths.TRANSPLANT / DONOR / "calib_stats.pt")
    sd = dict(iter_tensors(paths.donor(DONOR), dtype=torch.float32))
    Q, _ = pca_basis(combined_cov(stats), WIDTH)
    heads = (dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim) * 2

    def mapped(l):
        src = donor_layer(sd, l)
        return map_attention(src, src["in_norm"], Q, *heads), norm_scale(stats.cov_in[l], Q)

    schemes = {
        "cycle (2+j, 14+j)": [(2 + j, 14 + j) for j in range(12)],
        "sequence (2+2j, 3+2j)": [(2 + 2 * j, 3 + 2 * j) for j in range(12)],
    }
    for name, pairs in schemes.items():
        errs = {r: [] for r in RANKS}
        for a, b in pairs:
            (A, sa), (B, sb) = mapped(a), mapped(b)
            for n in ("q", "k", "v", "o"):
                delta = (sb / sa if n != "o" else 1.0) * B[n + "_w"] - A[n + "_w"]
                for r in RANKS:
                    errs[r].append(rel_error(delta, r))
        print(
            f"{name:24s} " + " | ".join(f"rank {r}: {sum(e) / len(e):.3f}" for r, e in errs.items())
        )


if __name__ == "__main__":
    main()
