"""Step 1 of the memory-sparsity study, on c0w-day0: who is talking, and can a memory stand in?

Measures, for every pass (prelude 0-1, core loop1 = passes 2-13, loop2 = 14-25, coda 26-27):
  1. error when the quietest s% of each matmul input is skipped     (zero)
  2. memory stand-ins for the skipped part: fixed mean, refresh-every-N  (mean, refN)
  3. can the previous token's quiet set predict this token's?        (prev, jacc)
  4. does loop-1's missing part look like loop-2's? (core i: pass 2+i vs 14+i)
  5. how much each whole pass changes the residual stream
Errors are relative: ||missing part|| / ||dense output||, per token, averaged.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sentinal.engine.load import load_checkpoint

LEVELS = (0.3, 0.4, 0.5, 0.6, 0.7)  # fraction of input values skipped
REFRESH = (4, 16)  # full dense pass every N tokens refreshes memory
SITES = ("qkv", "gu", "down")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--out", default="/data/sparsity/stats_c0w.json")
    return ap.parse_args()


def load_tokens(path, need, vocab):
    """Read the last `need` tokens; detect uint32 vs uint16 by checking the id range."""
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        ids = torch.from_numpy(np.asarray(data[-need:]).astype(np.int64))
        if ids.max() < vocab:
            print(f"corpus {path}: {dt.__name__}, {len(data):,} tokens")
            return ids
    raise ValueError("token ids out of range for both uint32 and uint16")


class Acc:
    """Running averages keyed by tuples."""

    def __init__(self):
        self.s, self.n = defaultdict(float), defaultdict(int)

    def add(self, key, t):
        self.s[key] += float(t.sum())
        self.n[key] += t.numel()

    def get(self, key):
        return self.s[key] / self.n[key] if self.n[key] else float("nan")


class Stats:
    def __init__(self, n_pre, n_core, n_loops, n_coda):
        self.n_pre, self.n_core = n_pre, n_core
        self.L = n_pre + n_core * n_loops + n_coda  # 28 passes
        self.acc = Acc()
        self.mean = {}  # (site, p, s) -> (sum of missing part, count)
        self.samples = defaultdict(list)  # (site, p) -> |x| samples for thresholds
        self.loop1_r = {}  # core i -> loop-1 missing part of down
        self.layer_in = {}
        self.p = -1  # current pass, set by block pre-hooks

    def loop_of(self, p):
        return (p - self.n_pre) // self.n_core

    # ---- 1-3: one matmul input ------------------------------------------------
    @torch.no_grad()
    def site(self, site, p, x, W):
        B, T, D = x.shape
        x, W = x.float(), W.float()
        y = x @ W.T  # dense output (bias left out)
        ny = y.norm(dim=-1).clamp_min(1e-6)
        rel = lambda e, n=ny: e.norm(dim=-1) / n

        flat = x.abs().flatten()  # thresholds for step 2
        pick = torch.randint(0, flat.numel(), (200_000,), device=x.device)
        self.samples[(site, p)].append(flat[pick].cpu())

        order = x.abs().argsort(dim=-1)  # quietest first, per token
        pos = torch.arange(T, device=x.device)
        half = None
        for s in LEVELS:
            skip = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
            skip.scatter_(-1, order[..., : int(D * s)], True)
            r = torch.where(skip, x, 0.0) @ W.T  # what the skipped voices said
            k = (site, p, s)

            self.acc.add(k + ("zero",), rel(r))
            if k in self.mean:  # mean from *earlier* batches
                tot, cnt = self.mean[k]
                self.acc.add(k + ("mean",), rel(r - tot / cnt))
            tot, cnt = self.mean.get(k, (0.0, 0))
            self.mean[k] = (tot + r.sum((0, 1)), cnt + B * T)

            for N in REFRESH:  # memory saved at last dense pass
                stand = r[:, (pos // N) * N]
                between = (pos % N) != 0
                self.acc.add(k + (f"ref{N}",), rel(r - stand)[:, between])

            r_prev = torch.where(skip[:, :-1], x[:, 1:], 0.0) @ W.T  # use t-1's quiet set
            self.acc.add(k + ("prev",), rel(r_prev, ny[:, 1:]))
            keep = ~skip
            inter = (keep[:, 1:] & keep[:, :-1]).sum(-1).float()
            union = (keep[:, 1:] | keep[:, :-1]).sum(-1).float()
            self.acc.add(k + ("jacc",), inter / union)

            if s == 0.5:
                half = (r, ny)
        return half

    # ---- 4: loop 1 vs loop 2 (core layer i = pass n_pre+i vs n_pre+n_core+i) ----
    @torch.no_grad()
    def cross(self, p, half):
        if not self.n_pre <= p < self.n_pre + 2 * self.n_core:
            return
        r, ny = half
        i = (p - self.n_pre) % self.n_core
        if self.loop_of(p) == 0:
            self.loop1_r[i] = r
            return
        r1 = self.loop1_r.pop(i)
        self.acc.add(("cross", i, "cos"), F.cosine_similarity(r, r1, dim=-1))
        self.acc.add(("cross", i, "zero"), r.norm(dim=-1) / ny)
        self.acc.add(("cross", i, "loop1"), (r - r1).norm(dim=-1) / ny)

    # ---- 5: whole pass ----------------------------------------------------------
    @torch.no_grad()
    def layer(self, p, h_out):
        h_in, h_out = self.layer_in.pop(p), h_out.float()
        self.acc.add(("layer", p, "change"), (h_out - h_in).norm(dim=-1) / h_in.norm(dim=-1))
        self.acc.add(("layer", p, "cos"), F.cosine_similarity(h_in, h_out, dim=-1))


@torch.no_grad()
def moe_dense(moe, x, loop):
    """Route exactly like MoE.forward, then rebuild the dense FFN of this loop.
    Returns (gate/up weights [2*8960, D], down input a [B,T,8960] with routing weights
    folded in, down weights [D, 8960], reconstructed output [B,T,D])."""
    B, T, D = x.shape
    flat = x.reshape(-1, D)
    logits = moe.router(flat).float() + moe.loop_bias[loop]
    probs = logits.softmax(-1)
    _, idx = torch.topk(logits + moe.balance_bias, moe.top_k, dim=-1)
    w = probs.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True) * moe.routed_scale
    idx, order = idx.sort(-1)
    w = w.gather(-1, order)
    assert (idx == idx[0]).all(), (
        "tokens picked different experts; this script assumes one set per loop"
    )
    sel = idx[0]

    ex = moe.experts
    G, U, Dn = (
        ex.gate[sel].float(),
        ex.up[sel].float(),
        ex.down[sel].float(),
    )  # [k,H,D],[k,H,D],[k,D,H]
    xf = flat.float()
    a = F.silu(torch.einsum("nd,ehd->neh", xf, G)) * torch.einsum("nd,ehd->neh", xf, U)
    a = a * w[..., None]  # [N, k, H]
    k, H = a.shape[1], a.shape[2]
    a = a.reshape(B, T, k * H)
    W_gu = torch.cat([G.reshape(-1, D), U.reshape(-1, D)])
    W_dn = Dn.permute(1, 0, 2).reshape(D, k * H)
    y = a @ W_dn.T
    return W_gu, a, W_dn, y


def attach(model, st):
    hooks = []
    blocks = list(model.prelude) + list(model.core.layers) + list(model.coda)

    def block_hooks(block):
        def pre(m, args, kwargs):
            st.p += 1
            h = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
            st.layer_in[st.p] = h.float()

        def post(m, args, kwargs, out):
            st.layer(st.p, out[0] if isinstance(out, tuple) else out)

        hooks.append(block.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(block.register_forward_hook(post, with_kwargs=True))

    def attn_hook(at):
        def hook(m, inp):
            W = torch.cat([at.q_proj.weight, at.k_proj.weight, at.v_proj.weight])
            st.site("qkv", st.p, inp[0], W)

        hooks.append(at.q_proj.register_forward_pre_hook(hook))

    def mlp_hooks(mlp):
        def gu(m, inp):
            st.site("gu", st.p, inp[0], torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight]))

        def dn(m, inp):
            st.cross(st.p, st.site("down", st.p, inp[0], mlp.down_proj.weight))

        hooks.append(mlp.gate_proj.register_forward_pre_hook(gu))
        hooks.append(mlp.down_proj.register_forward_pre_hook(dn))

    def moe_hooks(moe):
        def pre(m, args, kwargs):
            x = args[0] if args else kwargs["x"]
            W_gu, a, W_dn, y = moe_dense(moe, x, st.loop_of(st.p))
            st.site("gu", st.p, x, W_gu)
            st.cross(st.p, st.site("down", st.p, a, W_dn))
            st.recon = y

        def post(m, args, kwargs, out):
            real = (out[0] if isinstance(out, tuple) else out).float()
            err = (real - st.recon).norm() / real.norm()
            st.recon_err = max(getattr(st, "recon_err", 0.0), err.item())

        hooks.append(moe.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(moe.register_forward_hook(post, with_kwargs=True))

    for b in blocks:
        block_hooks(b)
    for b in list(model.prelude) + list(model.coda):
        attn_hook(b.self_attn)
        mlp_hooks(b.mlp)
    for c in model.core.layers:
        attn_hook(c.self_attn)
        for at in c.self_attn_extra:
            attn_hook(at)
        moe_hooks(c.moe)
    return hooks


def report(st, args):
    g, L = st.acc.get, st.L
    cols = ["zero", "mean"] + [f"ref{N}" for N in REFRESH] + ["prev", "jacc"]

    print(f"\nmoe recon err (must be ~1e-3 or less): {st.recon_err:.2e}")
    print("\n== 1-3. skip quietest s% of inputs: relative output error, avg over passes ==")
    print(f"{'site':5} {'s':>4} " + " ".join(f"{c:>7}" for c in cols))
    for site in SITES:
        for s in LEVELS:
            v = [sum(g((site, p, s, c)) for p in range(L)) / L for c in cols]
            print(f"{site:5} {s:4.1f} " + " ".join(f"{x:7.3f}" for x in v))

    print("\n== per pass, down site, s=0.5 | whole-pass change ==")
    print(
        f"{'pass':>4} {'where':>7} {'zero':>7} {'ref16':>7} {'prev':>7} {'jacc':>6} | {'change':>7} {'cos':>6}"
    )
    for p in range(L):
        if p < st.n_pre:
            where = f"pre{p}"
        elif p < st.n_pre + 2 * st.n_core:
            where = f"L{st.loop_of(p) + 1}c{(p - st.n_pre) % st.n_core}"
        else:
            where = f"coda{p - st.n_pre - 2 * st.n_core}"
        k = ("down", p, 0.5)
        print(
            f"{p:4d} {where:>7} {g(k + ('zero',)):7.3f} {g(k + ('ref16',)):7.3f} {g(k + ('prev',)):7.3f} "
            f"{g(k + ('jacc',)):6.3f} | {g(('layer', p, 'change')):7.3f} {g(('layer', p, 'cos')):6.3f}"
        )

    print("\n== loop 1 -> loop 2 (down, s=0.5): can loop-1's missing part stand in? ==")
    print(f"{'core':>4} {'cos':>6} {'zero':>7} {'loop1':>7}")
    for i in range(st.n_core):
        print(
            f"{i:4d} {g(('cross', i, 'cos')):6.3f} {g(('cross', i, 'zero')):7.3f} "
            f"{g(('cross', i, 'loop1')):7.3f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"|".join(map(str, k)): g(k) for k in st.acc.n}, indent=1))
    q = torch.tensor(LEVELS)
    thr = {
        f"{site}.{p}": torch.quantile(torch.cat(v).float(), q)
        for (site, p), v in st.samples.items()
    }
    torch.save({"levels": LEVELS, "thresholds": thr}, out.with_suffix(".thresholds.pt"))
    print(f"\nsaved {out} and {out.with_suffix('.thresholds.pt')}")


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_checkpoint(args.ckpt).eval()
    vocab = model.embed_tokens.num_embeddings
    ids = load_tokens(args.corpus, args.seqs * args.seq_len, vocab).view(args.seqs, args.seq_len)

    n_loops = model.core.layers[0].moe.loop_bias.shape[0]
    st = Stats(len(model.prelude), len(model.core.layers), n_loops, len(model.coda))
    hooks = attach(model, st)
    with torch.no_grad():
        for b in range(0, args.seqs, args.batch):
            x = ids[b : b + args.batch].cuda()
            st.p = -1
            out = model(x)
            if isinstance(out, dict):
                logits = out["logits"]
            elif isinstance(out, tuple):
                logits = out[0]
            else:
                logits = getattr(out, "logits", out)
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), x[:, 1:].flatten())
            assert st.p == st.L - 1, f"ran {st.p + 1} passes, expected {st.L}"
            print(f"batch {b // args.batch}: loss {loss.item():.3f} nats/token")
    for h in hooks:
        h.remove()
    report(st, args)


if __name__ == "__main__":
    main()
