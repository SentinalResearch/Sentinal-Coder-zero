"""Simulate a truly looped (Relaxed Recursive) Sentinal core, training-free.

Each core layer runs two loops that today use different weights (donor 2+i and 14+i).
We replace them with ONE shared weight + a small per-loop rank-r 'memory' (truncated SVD
of that loop's difference from the shared weight). The memory is merged into the weights,
so the math equals SHARED + LoRA and every eval script/engine measures it unchanged:

    SENTINAL_SHARE="init=avg,rank=256,parts=ffn+attn,align=1" python scripts/eval_bpb.py ...

init  = avg | loop1 | loop2 | none  (none = only align: must reproduce dense bpb exactly)
rank  = per-loop memory rank (0 = fully shared)
parts = ffn | attn | ffn+attn
align = 1: reorder loop-2 FFN neurons to match loop-1 first (function-preserving)
only  = apply only to checkpoints whose path contains this text (default c0w)
"""

import os
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

CACHE = Path(os.environ.get("SENTINAL_SHARE_CACHE", "/data/share"))


def parse(spec):
    o = dict(init="avg", rank=256, parts="ffn+attn", align=1, only="c0w")
    for part in spec.split(","):
        k, v = (s.strip() for s in part.split("="))
        assert k in o, f"unknown key {k!r}, use {list(o)}"
        o[k] = type(o[k])(v)
    assert o["init"] in ("avg", "loop1", "loop2", "none")
    return o


@torch.no_grad()
def lowrank(D, r):
    """Best rank-r approximation of D, and the share of D's energy it keeps."""
    if r <= 0:
        return torch.zeros_like(D), 0.0
    U, S, Vh = torch.linalg.svd(D.float(), full_matrices=False)
    r = min(r, S.numel())
    approx = (U[:, :r] * S[:r]) @ Vh[:r]
    kept = ((S[:r] ** 2).sum() / (S**2).sum().clamp_min(1e-12)).item()
    return approx.to(D.dtype), kept


class Tally:
    def __init__(self):
        self.stats = defaultdict(list)  # part -> [(diff, kept, left)]
        self.orig = self.new = 0

    @torch.no_grad()
    def relax(self, W0, W1, o, part):
        """Two loop weights -> shared + per-loop rank-r memory (merged back)."""
        self.orig += W0.numel() + W1.numel()
        if o["init"] == "none":
            self.new += W0.numel() + W1.numel()
            return W0, W1
        S = {"avg": (W0 + W1) / 2, "loop1": W0, "loop2": W1}[o["init"]]
        self.new += S.numel()
        out = []
        for W in (W0, W1):
            D = W - S
            if D.norm() == 0:  # this loop *is* the shared weight
                out.append(W)
                continue
            approx, kept = lowrank(D, o["rank"])
            if o["rank"] > 0:
                self.new += min(o["rank"], min(D.shape)) * sum(D.shape)
            self.stats[part].append(
                (
                    (D.norm() / W.norm()).item(),  # how different from shared
                    kept,  # energy the memory keeps
                    ((D - approx).norm() / W.norm()).item(),  # error left after memory
                )
            )
            out.append(S + approx)
        return out


@torch.no_grad()
def align_perm(G0, U0, D0, G1, U1, D1, cache):
    """Reorder loop-2 neurons to best match loop-1 (Hungarian on cosine similarity)."""
    if cache.exists():
        return torch.load(cache).to(G1.device)
    from scipy.optimize import linear_sum_assignment

    feat = lambda G, U, D: F.normalize(torch.cat([G, U, D.T], 1).float(), dim=1)
    sim = feat(G0, U0, D0) @ feat(G1, U1, D1).T  # [H, H]
    _, perm = linear_sum_assignment(sim.cpu().numpy(), maximize=True)
    perm = torch.as_tensor(perm, dtype=torch.long)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(perm, cache)
    return perm.to(G1.device)


@torch.no_grad()
def share_core(model, o, ckpt_name):
    t = Tally()
    align_gain = []
    for i, c in enumerate(model.core.layers):
        if "attn" in o["parts"]:
            A0, A1 = c.self_attn, c.self_attn_extra[0]
            for n in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ):  # biases and head gates stay per loop
                w0, w1 = getattr(A0, n).weight, getattr(A1, n).weight
                N0, N1 = t.relax(w0.data, w1.data, o, "attn")
                w0.data.copy_(N0)
                w1.data.copy_(N1)

        if "ffn" in o["parts"]:
            ex = c.moe.experts
            loop_of = c.moe.loop_bias.argmax(0).tolist()
            E = [[e for e, le in enumerate(loop_of) if le == l] for l in (0, 1)]
            k, H, Dm = len(E[0]), ex.gate.shape[1], ex.gate.shape[2]

            def full(l):  # one loop's whole FFN
                return (
                    ex.gate[E[l]].reshape(-1, Dm),
                    ex.up[E[l]].reshape(-1, Dm),
                    ex.down[E[l]].permute(1, 0, 2).reshape(Dm, -1),
                )

            (G0, U0, D0), (G1, U1, D1) = full(0), full(1)
            if o["align"]:
                before = ((G1 - G0).norm() / G1.norm()).item()
                perm = align_perm(G0, U0, D0, G1, U1, D1, CACHE / f"perm_{ckpt_name}_core{i}.pt")
                G1, U1, D1 = G1[perm], U1[perm], D1[:, perm]
                align_gain.append((before, ((G1 - G0).norm() / G1.norm()).item()))

            G0, G1 = t.relax(G0, G1, o, "ffn")
            U0, U1 = t.relax(U0, U1, o, "ffn")
            D0, D1 = t.relax(D0, D1, o, "ffn")
            for l, (G, U, D) in enumerate(((G0, U0, D0), (G1, U1, D1))):
                ex.gate.data[E[l]] = G.reshape(k, H, Dm)
                ex.up.data[E[l]] = U.reshape(k, H, Dm)
                ex.down.data[E[l]] = D.reshape(Dm, k, H).permute(1, 0, 2)
    return t, align_gain


def maybe_share(model, ckpt):
    spec = os.environ.get("SENTINAL_SHARE")
    if not spec:
        return model
    o = parse(spec)
    name = Path(ckpt).name
    if o["only"] not in str(ckpt):
        return model
    t, gain = share_core(model, o, name)
    print(f"[share] {name}: {o}")
    if gain:
        b, a = (sum(x) / len(x) for x in zip(*gain))
        print(f"[share] ffn neuron alignment: loop1-vs-loop2 difference {b:.3f} -> {a:.3f}")
    for part, rows in t.stats.items():
        diff, kept, left = (sum(x) / len(x) for x in zip(*rows))
        print(
            f"[share] {part:4}: loop differs from shared by {diff:.3f}, "
            f"memory keeps {kept:.1%} of that, error left {left:.3f}"
        )
    if t.orig:
        print(
            f"[share] shared parts: {t.orig / 1e6:.0f}M -> {t.new / 1e6:.0f}M params "
            f"({1 - t.new / t.orig:.0%} saved)"
        )
    return model
