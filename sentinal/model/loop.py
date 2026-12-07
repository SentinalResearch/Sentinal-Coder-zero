"""The looped core: n_core shared layers run n_loops times, with an exit gate after each loop.

Per-token early exit at inference (skipping loops for easy tokens) needs KV handling for exited
tokens; that comes with generation in M9/M10. Here the gate's logits are computed and returned
for every loop so the trainer can supervise them.
"""

from __future__ import annotations

import torch
from torch import nn

from sentinal.config import SentinalConfig
from sentinal.model.layers import GQAttention, LoopLoRA
from sentinal.model.moe import MoE


class CoreLayer(nn.Module):
    def __init__(self, cfg: SentinalConfig, is_global: bool):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.self_attn = self._make_attn(cfg, is_global)

        self.self_attn_extra = (
            nn.ModuleList([self._make_attn(cfg, is_global) for _ in range(cfg.max_loops - 1)])
            if cfg.attn_per_loop
            else None
        )

        if cfg.loop_lora_rank > 0:
            self.self_attn.lora = LoopLoRA(
                cfg.max_loops,
                cfg.loop_lora_rank,
                cfg.d_model,
                cfg.n_heads * cfg.head_dim,
                cfg.n_kv_heads * cfg.head_dim,
                cfg.qkv_bias,
            )

        self.post_attention_layernorm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.moe = MoE(
            cfg.d_model,
            cfg.n_experts,
            cfg.top_k,
            cfg.expert_hidden,
            cfg.n_shared_experts,
            cfg.routing_memory,
            cfg.max_loops,
        )

    def attn_for(self, loop_idx):
        if self.self_attn_extra is None or loop_idx == 0:
            return self.self_attn
        return self.self_attn_extra[loop_idx - 1]

    def forward(self, x, cos, sin, memory, loop_idx, attn_mask=None):
        x = x + self.attn_for(loop_idx)(
            self.input_layernorm(x), cos, sin, loop_idx, attn_mask=attn_mask
        )
        y, memory, probs = self.moe(self.post_attention_layernorm(x), memory, loop_idx)
        return x + y, memory, probs

    @staticmethod
    def _make_attn(cfg, is_global):
        return GQAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.qkv_bias,
            window=None if is_global else cfg.sliding_window,
            qk_norm=cfg.qk_norm,
            output_gate=cfg.attn_output_gate,
            eps=cfg.rms_eps,
        )


class ExitGate(nn.Module):
    """Per-token logit for 'stop looping now', from the hidden state and how much routing changed."""

    def __init__(self, d_model: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(d_model, eps=eps)
        self.proj = nn.Linear(d_model + 1, 1)

    def forward(self, h: torch.Tensor, change: torch.Tensor) -> torch.Tensor:  # -> (B, T)
        feats = torch.cat([self.norm(h), change.unsqueeze(-1).to(h.dtype)], dim=-1)
        return self.proj(feats).squeeze(-1)


class LoopedCore(nn.Module):
    def __init__(self, cfg: SentinalConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            CoreLayer(cfg, is_global=(i + 1) % cfg.global_every == 0) for i in range(cfg.n_core)
        )
        self.loop_emb = nn.Parameter(torch.zeros(cfg.max_loops, cfg.d_model))  # zero = identity
        self.exit_gate = ExitGate(cfg.d_model, cfg.rms_eps) if cfg.exit_gate else None

    def forward(self, x, cos, sin, n_loops: int, attn_mask=None, between=None):
        B, T, _ = x.shape
        memories = [None] * len(self.layers)  # routing memory m(k-1) per layer
        prev_probs = [None] * len(self.layers)  # last loop's routing, used when memory is off
        gate_logits = []

        for k in range(n_loops):
            x = x + self.loop_emb[k]
            changes = []
            for i, layer in enumerate(self.layers):
                ref = memories[i] if layer.moe.routing_memory else prev_probs[i]
                x, memories[i], probs = layer(x, cos, sin, memories[i], k, attn_mask=attn_mask)
                change = (
                    torch.ones(B * T, device=x.device)
                    if ref is None
                    else (probs - ref).abs().sum(-1)
                )
                changes.append(change)
                prev_probs[i] = probs

            if self.exit_gate is not None:
                routing_change = torch.stack(changes).mean(0).view(B, T)
                gate_logits.append(self.exit_gate(x, routing_change))

            if between is not None and k < n_loops - 1:
                x = between(k, x)  # e.g. the planner: think about the future before the next loop

        return x, gate_logits
