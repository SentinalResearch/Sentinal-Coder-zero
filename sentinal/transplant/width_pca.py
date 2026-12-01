"""One PCA basis Q (d x d') for the whole residual stream, plus per-norm scale corrections.

Covariances are uncentered (x x^T), which is what RMSNorm sees. Each location is normalized
by its trace before summing, so layers with huge activations don't dominate the basis.
"""

from __future__ import annotations

import math

import torch


def combined_cov(stats) -> torch.Tensor:
    C = torch.zeros_like(stats.cov_final)
    for cov in [*stats.cov_in, *stats.cov_mid, stats.cov_final]:
        C += cov / cov.diagonal().sum()
    return C


def pca_basis(cov: torch.Tensor, k: int) -> tuple[torch.Tensor, float]:
    evals, evecs = torch.linalg.eigh(cov)
    order = evals.argsort(descending=True)
    Q = evecs[:, order[:k]]
    return Q.float(), float(evals[order[:k]].sum() / evals.sum().item())


def energy_retained(cov: torch.Tensor, Q: torch.Tensor) -> float:
    Qd = Q.double()
    return ((Qd.T @ cov @ Qd).diagonal().sum() / cov.diagonal().sum()).item()


def norm_scale(cov: torch.Tensor, Q: torch.Tensor) -> float:
    """RMSNorm over d' dims of Q^T x, rescaled to match Q^T (RMSNorm over d dims of x).

    ||Q^T x||^2 ≈ E ||x||^2 (E = energy kept), so the new norm must be multiplied by sqrt(d E / d').
    """
    d, k = Q.shape
    return math.sqrt(d * energy_retained(cov, Q) / k)
