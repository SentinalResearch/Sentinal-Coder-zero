"""FFN neurons -> experts: importance, co-activation grouping, and router fitting."""

from __future__ import annotations

import torch


def importance(act_abs_sum: torch.Tensor, n_tokens: int, down_w: torch.Tensor) -> torch.Tensor:
    """How much each neuron contributes: mean |activation| x size of its output weights."""
    return (act_abs_sum.float() / n_tokens) * down_w.norm(dim=0)


def select_top(scores: torch.Tensor, k: int) -> torch.Tensor:
    return scores.topk(k).indices.sort().values


def spectral_groups(
    act_samples: torch.Tensor, ids: torch.Tensor, group_size: int
) -> list[torch.Tensor]:
    """Order neurons by their main co-activation direction, then cut into equal groups.

    Neurons that fire on the same tokens land next to each other, so a group behaves like an expert.
    len(ids) must be a multiple of group_size.
    """

    prof = act_samples[:, ids].float().T  # (n_neurons, n_samples)
    prof = prof - prof.mean(1, keepdim=True)
    prof = prof / (prof.norm(dim=1, keepdim=True) + 1e-6)
    U, _, _ = torch.pca_lowrank(prof, q=2, center=False)
    order = U[:, 0].argsort()
    return [ids[order[i : i + group_size]] for i in range(0, len(ids), group_size)]


def fit_router(X: torch.Tensor, Y: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """Ridge regression: router rows W (G, d') so X @ W.T predicts each group's activity Y (S, G)."""
    X, Y = X.double(), Y.double()
    A = X.T @ X
    A += ridge * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype)
    return torch.linalg.solve(A, X.T @ Y).T.float()
