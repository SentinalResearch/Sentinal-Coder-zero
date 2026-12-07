"""Sentinal-Coder: prelude -> looped MoE core (+ exit gate) -> coda -> LM head, plus an MTP head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sentinal.config import SentinalConfig
from sentinal.model.layers import DecoderBlock, RotaryEmbedding
from sentinal.model.loop import LoopedCore
from sentinal.model.plan import Drafter, Planner


def dense_block(cfg: SentinalConfig, window: int | None) -> DecoderBlock:
    return DecoderBlock(
        cfg.d_model,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.dense_ffn_hidden,
        cfg.qkv_bias,
        cfg.rms_eps,
        window,
        qk_norm=cfg.qk_norm,
        output_gate=cfg.attn_output_gate,
    )


class MTPHead(nn.Module):
    """Multi-token prediction (DeepSeek-V3 style): from h_t and the embedding of token t+1, predict t+2.

    Output position t predicts token t+2, so mtp_logits[:, :-1] is compared with input_ids[:, 2:].
    At inference this head drafts an extra token for self-speculative decoding.
    """

    def __init__(self, cfg: SentinalConfig):
        super().__init__()
        self.h_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.e_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = dense_block(cfg, cfg.sliding_window)
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)

    def forward(self, h, input_ids, cos, sin, embed: nn.Embedding, out_w: torch.Tensor):
        e = embed(input_ids[:, 1:])  # token t+§
        z = self.proj(torch.cat([self.h_norm(h[:, :-1]), self.e_norm(e)], dim=-1))
        z = self.block(z, cos[:-1], sin[:-1])
        return F.linear(self.norm(z), out_w)  # (B, T-1, V)


class SentinalModel(nn.Module):
    def __init__(self, cfg: SentinalConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.prelude = nn.ModuleList(
            dense_block(cfg, cfg.sliding_window) for _ in range(cfg.n_prelude)
        )
        self.core = LoopedCore(cfg)
        self.coda = nn.ModuleList(
            dense_block(
                cfg, None if (cfg.coda_last_global and i == cfg.n_coda - 1) else cfg.sliding_window
            )
            for i in range(cfg.n_coda)
        )
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mtp = MTPHead(cfg) if cfg.mtp_heads > 0 else None

        self.apply(self._init_weights)
        self._rest_identity_parts()
        self.planner = Planner(cfg.d_model, cfg.rms_eps, cfg.plan_mode) if cfg.plan else None
        self.drafter = Drafter(cfg.d_model) if cfg.plan else None

    # ----------------------- init
    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def _rest_identity_parts(self) -> None:
        """Parts that must start as a no-op (apply() above overwrote the attention gates)."""
        for m in self.modules():
            if (
                getattr(m, "gate_proj", None) is not None
                and isinstance(m.gate_proj, nn.Linear)
                and m.gate_proj.out_features == self.cfg.n_heads
            ):
                nn.init.zeros_(m.gate_proj.weight)  # attention output gate -> 1
            if hasattr(m, "loop_bias"):
                nn.init.zeros_(m.loop_bias)
            if hasattr(m, "mem_proj"):
                nn.init.zeros_(m.mem_proj)
                nn.init.zeros_(m.mem_alpha)
        nn.init.zeros_(self.core.loop_emb)

    def ending(self, z):
        """the model's own output head: lm_head(norm(z))."""
        return F.linear(self.norm(z), self.output_weight())

    def draft(self, h1):
        """The model's own branches from the loop-1 state (ids discrete, log-probs detached)."""
        k = self.cfg.plan_k
        lp1 = self.ending(self.drafter.first(h1)).float().log_softmax(-1)
        cand_lp, cand = lp1.topk(k, dim=-1)
        lp2 = self.ending(self.drafter.second(h1, self.embed_tokens(cand))).float().log_softmax(-1)
        next_lp, nxt = lp2.max(-1)
        return dict(cand=cand, cand_lp=cand_lp.detach(), next=nxt, next_lp=next_lp.detach())

    # --------------------------- forward
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.cfg.tie_embeddings else self.lm_head.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        n_loops: int | None = None,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        plan: dict | str | None = None,
        plan_keep: torch.Tensor | None = None,
    ) -> dict:
        """positions/attn_mask: optional custom layout (e.g. branch trees). Default = plain causal."""
        T = input_ids.shape[1]
        x = self.embed_tokens(input_ids)
        if positions is None:
            positions = torch.arange(T, device=input_ids.device)
        cos, sin = self.rope(positions, x.dtype)

        extra, between = {}, None
        if self.planner is not None and plan is not None:

            def between(k, x):
                if k != 0:
                    return x
                extra["h_loop1"] = x
                br = self.draft(x) if isinstance(plan, str) else plan
                extra["branches"] = br
                return self.planner(x, self.embed_tokens, br, plan_keep)

        for block in self.prelude:
            x = block(x, cos, sin, attn_mask=attn_mask)
        x, gate_logits = self.core(
            x, cos, sin, n_loops or self.cfg.max_loops, attn_mask=attn_mask, between=between
        )
        for block in self.coda:
            x = block(x, cos, sin, attn_mask=attn_mask)
        h = self.norm(x)
        out = {"logits": F.linear(h, self.output_weight()), "gate_logits": gate_logits, "hidden": h}
        if self.mtp is not None and attn_mask is None:  # MTP assumes a plain causal sequence
            out["mtp_logits"] = self.mtp(
                h, input_ids, cos, sin, self.embed_tokens, self.output_weight()
            )
        out.update(extra)
        return out

    # -------------------------- Helpers
    def moe_layers(self):
        return [layer.moe for layer in self.core.layers]

    def set_top_k(self, k: int, rescale: bool = True) -> None:
        """Change experts per token at runtime.

        rescale=True : kept experts share the full weight (each counts top_k_built / k times more)
        rescale=False: each kept expert keeps the weight it had with all top_k_built active
        """
        for moe in self.moe_layers():
            assert 1 <= k <= moe.n_experts
            moe.top_k = k
            moe.routed_scale = 1.0 if rescale else k / self.cfg.top_k

    def num_params(self, exclude_extras: bool = False) -> int:
        """exclude_extras drops the MTP head, loop embeddings and exit gate (not in config counts)."""
        skip = ("mtp.", "core.loop_emb", "core.exit_gate.") if exclude_extras else ()
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith(skip))


def lm_losses(out: dict, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """Next-token loss, plus the MTP loss (token t+2) when the head exists."""
    V = out["logits"].shape[-1]

    losses = {
        "lm": F.cross_entropy(
            out["logits"][:, :-1].reshape(-1, V).float(), input_ids[:, 1:].reshape(-1)
        )
    }

    if "mtp_logits" in out:
        losses["mtp"] = F.cross_entropy(
            out["mtp_logits"][:, :-1].reshape(-1, V).float(), input_ids[:, 2:].reshape(-1)
        )

    return losses
