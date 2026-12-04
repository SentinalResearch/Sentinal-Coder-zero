"""Trace mode: record what happens inside every pass while decoding.

TraceEngine runs the reference forward unchanged and records, for the LAST position of each step:
logit lens per pass, watched-token ranks, residual update size, MoE routing (experts, weights,
margin, share on the loop's own donor layer, change vs previous loop), attention focus, exit gate.
generate_traced() writes one JSON line per generated token (plus a meta line first).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from sentinal.engine.reference import ReferenceEngine
from sentinal.engine.sampling import GenConfig, pick


def _top(probs: torch.Tensor, k: int, tok) -> list[dict]:
    p, i = probs.topk(k)
    return [
        {"id": int(a), "tok": tok.decode([int(a)]) if tok else None, "p": round(float(b), 4)}
        for a, b in zip(i, p)
    ]


class TraceEngine(ReferenceEngine):
    def __init__(
        self,
        model,
        max_len: int,
        tok=None,
        top: int = 5,
        watch: dict[str, int] | None = None,
        n_loops: int | None = None,
    ):
        super().__init__(model, max_len, n_loops)
        self.tok, self.top, self.watch = tok, top, watch or {}
        self.n_per = self.cfg.n_experts // self.cfg.max_loops  # experts per donar
        self.recording = False

    # ---------------------------------------------------------------- hooks
    def _on_attn(self, p, attn, q, K, mask):
        if not self.recording:
            return
        H, KV, hd = attn.n_heads, attn.n_kv_heads, attn.head_dim
        q1 = q[0, :, -1].float()  # (H, hd) last query
        keys = K[0].float().repeat_interleave(H // KV, 0)  # (H, n, hd)
        s = (keys @ q1.unsqueeze(-1)).squeeze(-1) / math.sqrt(hd)  # (H, n), same scale as SDPA
        if isinstance(mask, torch.Tensor):  # (H, n), same scale as SDPA
            s = s.masked_fill(~mask[-1], float("-inf"))
        w = s.softmax(-1)
        ent = -(w * w.clamp_min(1e-12).log()).sum(-1)
        mean_w = w.mean(0)
        top = mean_w.topk(min(3, mean_w.numel()))
        self._rec[p]["attn"] = {
            "entropy": round(float(ent.mean()), 3),
            "entropy_per_head": [round(float(e), 2) for e in ent],
            "top_pos": [int(i) for i in top.indices],
            "top_w": [round(float(v), 3) for v in top.values],
            "sink": round(float(mean_w[0]), 3),
        }

    def _on_moe(self, p, k, moe, probs, memory):
        if not self.recording:
            return
        pr = probs[-1].float()
        bias = getattr(moe, "balance_bias", None)
        score = pr.clamp_min(1e-30).log() + (bias.float() if bias is not None else 0.0)
        order = score.argsort(descending=True)  # Same order top-k uses
        idx = order[: moe.top_k]
        w = pr[idx] / pr[idx].sum()
        margin = (
            float(score[order[moe.top_k - 1]] - score[order[moe.top_k]])
            if moe.top_k < pr.numel()
            else None
        )
        home = range(k * self.n_per, (k + 1) * self.n_per)
        j = p - self.layout.n_prelude - k * self.layout.n_core
        prev = self._prev_probs.get(j)
        change = float((pr - prev).abs().sum()) if prev is not None else None
        self._prev_probs[j] = pr
        self._loop_change.setdefault(k, []).append(1.0 if change is None else change)
        self._rec[p]["moe"] = {
            "experts": idx.tolist(),
            "weights": [round(float(x), 3) for x in w],
            "home_frac": round(
                float(sum(wi for e, wi in zip(idx.tolist(), w.tolist()) if e in home)), 3
            ),
            "margin": None if margin is None else round(margin, 3),
            "change_vs_prev_loop": None if change is None else round(change, 3),
            "memory_norm": None if memory is None else round(float(memory[-1].norm()), 3),
        }

    def _on_pass(self, p, x):
        if self.recording:
            self._hidden[p] = x[0, -1].float().clone()

    def _on_loop_end(self, k, x):
        if not self.recording:
            return
        change = sum(self._loop_change[k]) / len(self._loop_change[k])
        entry = {"loop": k + 1, "routing_change": round(change, 3)}
        gate = self.model.core.exit_gate
        if gate is not None:
            c = torch.tensor([[change]], device=x.device, dtype=x.dtype)
            logit = float(gate(x[:, -1:], c)[0, 0])
            entry.update(exit_logit=round(logit, 3), p_exit=round(1 / (1 + math.exp(-logit)), 3))
        self._loops.append(entry)

    # ---------------------------------------------------------------- one step
    def forward(self, input_ids: torch.Tensor, record: bool = False) -> torch.Tensor:
        self.recording = record
        if record:
            self._rec = {p: {} for p in range(self.layout.n_passes)}
            self._hidden = {}  # pass -> hidden state (last position)
            self._prev_probs = {}  # core layer -> loop-1 routing probs
            self._loop_change = {}  # loop -> list of routing changes
            self._loops = []  # one summary per loop, in order
        try:
            return super().forward(input_ids)
        finally:
            self.recording = False

    @torch.inference_mode()
    def record(self, final_logits: torch.Tensor, chosen: int) -> dict:
        """Build the trace entry for the step just run. final_logits: (V,) last position."""
        m, P = self.model, self.layout.n_passes
        Hs = torch.stack([self._hidden[p] for p in range(P)])  # (P, d)
        lens = F.linear(m.norm(Hs.to(m.norm.weight.dtype)), m.output_weight()).float().softmax(-1)
        fprobs = final_logits.float().softmax(-1)
        passes, prev = [], None
        for p in range(P):
            h = Hs[p]
            entry = {
                "pass": p,
                "name": self.layout.name(p),
                "lens": {
                    "top": _top(lens[p], self.top, self.tok),
                    "p_chosen": round(float(lens[p, chosen]), 4),
                    "rank_chosen": int((lens[p] > lens[p, chosen]).sum()),
                },
                "watch": {n: int((lens[p] > lens[p, i]).sum()) for n, i in self.watch.items()},
                "h_norm": round(float(h.norm()), 2),
                "update": None
                if prev is None
                else round(float((h - prev).norm() / prev.norm()), 3),
                **self._rec[p],
            }
            passes.append(entry)
            prev = h
        ent = float(-(fprobs * fprobs.clamp_min(1e-12).log()).sum())
        return {
            "token_id": chosen,
            "token": self.tok.decode([chosen]) if self.tok else None,
            "final": {
                "top": _top(fprobs, self.top, self.tok),
                "entropy": round(ent, 3),
                "watch": {n: int((fprobs > fprobs[i]).sum()) for n, i in self.watch.items()},
            },
            "passes": passes,
            "loops": self._loops,
        }


@torch.inference_mode()
def generate_traced(
    engine: TraceEngine,
    prompt_ids: list[int],
    gc: GenConfig,
    out_path: Path,
    meta: dict | None = None,
) -> list[int]:
    device = engine.cache.k.device
    gen = torch.Generator(device=device).manual_seed(gc.seed) if gc.temperature > 0 else None
    engine.reset()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out: list[int] = []
    with out_path.open("w") as f:
        f.write(
            json.dumps(
                {
                    "type": "meta",
                    **(meta or {}),
                    "prompt_tokens": len(prompt_ids),
                    "passes": [engine.layout.name(p) for p in range(engine.layout.n_passes)],
                    "top_k": engine.model.moe_layers()[0].top_k,
                    "experts_per_donor_layer": engine.n_per,
                    "watch": engine.watch,
                }
            )
            + "\n"
        )
        ids = torch.tensor([prompt_ids], device=device)
        while True:
            logits = engine.forward(ids, record=True)[0, -1]
            nxt = pick(logits, gc, gen)
            rec = engine.record(logits, nxt)
            f.write(
                json.dumps(
                    {"type": "step", "step": len(out), "position": engine.cache.pos - 1, **rec}
                )
                + "\n"
            )
            out.append(nxt)
            if len(out) >= gc.max_new_tokens or nxt in gc.stop_ids:
                break
            ids = torch.tensor([[nxt]], device=device)
    return out
