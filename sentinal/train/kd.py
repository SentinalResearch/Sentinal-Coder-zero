"""Knowledge distillation pieces: the chunked KD loss, the student wrapper FSDP shards as its root,
and the top-k / learning-rate schedules."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def _chunk_loss(h, W, t, y):
    s_lp = F.linear(h, W).float().log_softmax(-1)  # student log-probs
    t_lp = t.float().log_softmax(-1)  # teacher log-probs
    kl = (t_lp.exp() * (t_lp - s_lp)).sum()  # KL(teacher || student)
    ce = F.nll_loss(s_lp, y, reduction="sum")  # plain next-token loss
    return kl, ce


def kd_loss(h, W, t_logits, targets, chunk: int = 512):
    """h (N, d) final hidden, W (V, d) head, t_logits (N, V), targets (N,) -> mean KL, mean CE.
    Chunked + recomputed in backward, so (N, V) float tensors never exist all at once."""
    N = h.shape[0]
    kl = ce = h.new_zeros((), dtype=torch.float32)
    for i in range(0, N, chunk):
        a, b = checkpoint(
            _chunk_loss,
            h[i : i + chunk],
            W,
            t_logits[i : i + chunk],
            targets[i : i + chunk],
            use_reentrant=False,
        )
        kl, ce = kl + a, ce + b
    return kl / N, ce / N


class KDStudent(nn.Module):
    """Wraps SentinalModel so the loss runs INSIDE forward. FSDP unshards the root's own weights
    (embeddings, final norm, LM head) only during forward, so the head must be used there."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, ids, t_logits, n_loops: int):
        m = self.m
        T = ids.shape[1]
        x = m.embed_tokens(ids)
        cos, sin = m.rope(torch.arange(T, device=ids.device), x.dtype)
        for block in m.prelude:
            x = block(x, cos, sin)
        x, _ = m.core(x, cos, sin, n_loops)
        for block in m.coda:
            x = block(x, cos, sin)
        h = m.norm(x)[:, :-1].reshape(-1, x.shape[-1])  # position t predicts t+1
        t = t_logits[:, :-1].reshape(-1, t_logits.shape[-1])
        return kd_loss(h, m.lm_head.weight, t, ids[:, 1:].reshape(-1))


def parse_k_schedule(spec: str) -> list[tuple[float, int]]:
    """'8:0,4:0.3' -> [(0.0, 8), (0.3, 4)]: k=8 from the start, k=4 from 30% of steps on."""
    out = sorted((float(f), int(k)) for k, f in (p.split(":") for p in spec.split(",")))
    assert out[0][0] == 0.0, "the schedule must say what k to start with (k:0)"
    return out


def k_at(schedule, step: int, total: int) -> int:
    f = step / max(1, total)
    return [k for start, k in schedule if start <= f][-1]


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    f = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f)))


def _sparse_chunk(h, W, tv, ti, y):
    s_lp = F.linear(h, W).float().log_softmax(-1)
    t_lp = tv.float()  # teacher top-K log-probs
    kl = (t_lp.exp() * (t_lp - s_lp.gather(-1, ti))).sum()  # KL over the teacher's top K
    ce = F.nll_loss(s_lp, y, reduction="sum")
    return kl, ce


def sparse_kd_loss(h, W, t_lp, t_idx, targets, chunk: int = 512):
    """Like kd_loss, but the teacher is given as its top-K log-probs (N, K) and token ids (N, K)."""
    N = h.shape[0]
    kl = ce = h.new_zeros((), dtype=torch.float32)
    for i in range(0, N, chunk):
        a, b = checkpoint(
            _sparse_chunk,
            h[i : i + chunk],
            W,
            t_lp[i : i + chunk],
            t_idx[i : i + chunk],
            targets[i : i + chunk],
            use_reentrant=False,
        )
        kl, ce = kl + a, ce + b
    return kl / N, ce / N


def student_hidden(m, ids, n_loops: int):
    """The model's forward up to the final norm (no LM head, no MTP)."""
    T = ids.shape[1]
    x = m.embed_tokens(ids)
    cos, sin = m.rope(torch.arange(T, device=ids.device), x.dtype)
    for block in m.prelude:
        x = block(x, cos, sin)
    x, _ = m.core(x, cos, sin, n_loops)
    for block in m.coda:
        x = block(x, cos, sin)
    return m.norm(x)


def save_kd_checkpoint(sd, cfg, k, mtp_sd, init_dir, out_dir, report):
    """Save in the engine's format: bf16 weights with this k baked into the experts, the untouched
    MTP head put back, config with top_k = k, the basis Q, and a report."""
    import json
    import shutil
    from pathlib import Path

    from safetensors.torch import save_file

    from sentinal.config import save_yaml

    sd = {n: t.detach().to("cpu", torch.bfloat16).contiguous() for n, t in sd.items()}
    scale = k / cfg.top_k
    for n in sd:
        if n.endswith("moe.experts.down"):
            sd[n] = (sd[n].float() * scale).to(torch.bfloat16)
    sd.update(mtp_sd)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    save_yaml(type(cfg)(**{**vars(cfg), "top_k": k}), out_dir / "config.yaml")
    if (Path(init_dir) / "Q.pt").exists():  # optional
        shutil.copy(Path(init_dir) / "Q.pt", out_dir / "Q.pt")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
