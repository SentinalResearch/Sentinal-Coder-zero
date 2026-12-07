"""Sentinal's thinking path: branches of the future, fed back between loop 1 and loop 2.

Planner: turns K branches per position (a candidate for token t+1 and the token that
  follows it) into a soft plan, mixes it with the current state and adds it to the
  stream. The output projection starts at zero, so a fresh planner changes nothing
  (day 0 = the transplanted model exactly). Where every branch is masked, it adds 0.
  mode="adapter" is the control: same module and budget, but it never sees branches.
Drafter: the model's own branches from the loop-1 state. head1 guesses token t+1 (its
  top-K are the candidates); head2 guesses the token after each candidate from the
  state plus the candidate's embedding (EAGLE-style). Both end in the model's own
  lm_head(norm(.)), so they only learn a small translation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MedusaBlock(nn.Module):
    """h + W2 silu(W1 h); W2 = 0 at start, so it begins as the identity."""

    def __init__(self, d: int):
        super().__init__()
        self.w1 = nn.Linear(d, d)
        self.w2 = nn.Linear(d, d)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, h):
        return h + self.w2(F.silu(self.w1(h)))


class Planner(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6, mode: str = "branches"):
        super().__init__()
        assert mode in ("branches", "adapter")
        self.mode = mode
        self.cand = nn.Linear(d, d, bias=False)
        self.next = nn.Linear(d, d, bias=False)
        self.conf = nn.Linear(2, d)  # log-probs of candidate and continuation
        self.plan_norm = nn.RMSNorm(d, eps=eps)
        self.state_norm = nn.RMSNorm(d, eps=eps)
        self.mix = nn.Linear(2 * d, d)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)  # day 0: adds exactly nothing

    def forward(self, x, embed, br: dict, keep=None):
        """x (B,T,d). br: cand/next (B,T,K) token ids, cand_lp/next_lp (B,T,K) log-probs.
        keep (B,T,K) bool: which branches each token may see (plan masking)."""
        if keep is None:
            keep = torch.ones_like(br["cand"], dtype=torch.bool)
        has_plan = keep.any(-1, keepdim=True).to(x.dtype)
        if self.mode == "adapter":
            plan = torch.zeros_like(x)
        else:
            conf = torch.stack([br["cand_lp"], br["next_lp"]], -1).to(x.dtype)
            b = self.cand(embed(br["cand"])) + self.next(embed(br["next"])) + self.conf(conf)
            w = (
                br["cand_lp"].float().masked_fill(~keep, -1e4).softmax(-1)
            )  # trust likelier branches
            plan = (w.to(x.dtype).unsqueeze(-1) * b).sum(-2)
        h = F.silu(self.mix(torch.cat([self.plan_norm(plan), self.state_norm(x)], -1)))
        return x + self.out(h) * has_plan


class Drafter(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.head1 = MedusaBlock(d)
        self.join = nn.Linear(2 * d, d)
        self.head2 = MedusaBlock(d)

    def first(self, h):
        """Features for token t + 1(feed to the model's ending)."""
        return self.head1(h)

    def second(self, h, cand_emb):
        """Feature for the token after each candidate. h (B,T, d), cand_emb (B, T,K, d)."""
        hk = h.unsqueeze(-2).expand_as(cand_emb)
        return self.head2(self.join(torch.cat([hk, cand_emb], -1)))
