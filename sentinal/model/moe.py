"""Mixture-of-experts feed-forward with aux-loss-free balancing and optional routing memory.

Routing: softmax over router logits; top-k experts per token; mixing weights renormalized over the
chosen k. A non-learned balance bias (DeepSeek-V3 style) is added only when CHOOSING experts, never to
the mixing weights, and is nudged toward under-used experts after each step.

Routing memory (Sentinal, Experiment 2), per token, inside one forward pass:
    p(k) = softmax(W_r h(k) + U m(k-1) + b_k)
    m(k) = a * m(k-1) + (1 - a) * p(k),   m(0) = 0,  a = sigmoid(alpha)
U and b_k start at zero, so a model with routing memory starts identical to one without.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sentinal.model.layers import SwiGLU


class Experts(nn.Module):
    """E SwiGLU experts as stacked weights (ready for grouped-GEMM kernels and for transplanting)."""

    def __init__(self, n: int, d_model: int, hidden: int, std: float = 0.02):
        super().__init__()
        self.gate = nn.Parameter(torch.randn(n, hidden, d_model) * std)
        self.up = nn.Parameter(torch.randn(n, hidden, d_model) * std)
        self.down = nn.Parameter(torch.randn(n, d_model, hidden) * std)

    def forward_one(self, e: int, x: torch.Tensor) -> torch.Tensor:  # x: (N, d)
        return F.linear(F.silu(F.linear(x, self.gate[e])) * F.linear(x, self.up[e]), self.down[e])


class MoE(nn.Module):
    balance_bias: torch.Tensor
    load_accum: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        top_k: int,
        expert_hidden: int,
        n_shared: int = 1,
        routing_memory: bool = False,
        max_loops: int = 1,
    ):
        super().__init__()
        self.n_experts, self.top_k, self.routing_memory = n_experts, top_k, routing_memory
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = Experts(n_experts, d_model, expert_hidden)
        self.shared = nn.ModuleList(SwiGLU(d_model, expert_hidden) for _ in range(n_shared))
        self.register_buffer("balance_bias", torch.zeros(n_experts))
        self.register_buffer(name="load_accum", tensor=torch.zeros(n_experts), persistent=False)
        self.loop_bias = nn.Parameter(torch.zeros(max_loops, n_experts))  # b_k, always on
        self.routed_scale = 1.0  # runtime multiplier on routed experts (top-k annealing)
        if routing_memory:
            self.mem_proj = nn.Parameter(torch.zeros(n_experts, n_experts))  # U
            self.mem_alpha = nn.Parameter(torch.zeros(()))  # a = sigmoid(0) = 0.5

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None, loop_idx: int = 0):
        """x: (B, T, d). memory: (B*T, E) or None. Returns (out, new_memory, probs)."""
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        logits = self.router(flat).float() + self.loop_bias[loop_idx]  # route in FP32
        if self.routing_memory and memory is not None:
            logits = logits + memory @ self.mem_proj.T
        probs = logits.softmax(-1)  # (N, E)

        _, idx = torch.topk(logits + self.balance_bias, self.top_k, dim=-1)  # bias on picks

        weights = probs.gather(-1, idx)
        weights = weights / weights.sum(-1, keepdim=True)

        out = torch.zeros_like(flat)
        for e in range(self.n_experts):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            y = self.experts.forward_one(e, flat[tok])
            out.index_add_(0, tok, y * (weights[tok, slot, None] * self.routed_scale).to(y.dtype))
        for s in self.shared:
            out = out + s(flat)

        with torch.no_grad():
            self.load_accum += torch.bincount(idx.flatten(), minlength=self.n_experts).float()
        content = self.router(flat).float() # What this token wants
        logits = content + self.loop_bias[loop_idx] # Where this loop is allowed to go
        new_memory = None
        if self.routing_memory:
            a = torch.sigmoid(self.mem_alpha)
            p_content = content.softmax(-1)
            prev = memory if memory is not None else torch.zeros_like(p_content)
            new_memory = a * prev + (1 - a) * p_content
        return out.reshape(B, T, D), new_memory, probs

    @torch.no_grad()
    def pop_load(self) -> torch.Tensor:
        """Tokens router to each expert since the last call (then reset). Trainer all-reduces across GPUs."""
        load = self.load_accum.clone()
        self.load_accum.zero_()
        return load

    @torch.no_grad()
    def update_balance_bias(self, load: torch.Tensor, rate: float = 1e-3) -> None:
        """Raise the bias of under-used experts, lower over-used ones(sign update, DeepSeek-V3)."""
        self.balance_bias += rate * torch.sign(load.mean() - load)
