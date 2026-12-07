"""Phase 2, step 1: does loop 1 already know the future?

Runs c0w-day0, keeps the hidden state after loop 1 (pass 13) and after the coda
(pass 27), and trains small probes ending in the model's own lm_head(norm(.)):
  linear: A h + b                 (A = I at start)
  mlp   : h + W2 silu(W1 h)       (Medusa-style drafter block, W2 = 0 at start)
to predict the token o = 1..4 steps ahead (o = 1 = next token, o >= 2 = future).
Early stopping on a validation split, so a probe never ends worse than identity.
Controls: unigram, ctx (current token -> t+o), and for o = 2 what usually follows
the true / predicted next token (does the model know more than its next guess?).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sentinal.engine.load import load_checkpoint

OFFSETS = (1, 2, 3, 4)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--train-seqs", type=int, default=256)
    ap.add_argument("--val-seqs", type=int, default=16)
    ap.add_argument("--test-seqs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="/data/phase2/probe_future_v2.json")
    return ap.parse_args()


def load_tokens(path, need, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        ids = torch.from_numpy(np.asarray(data[-need:]).astype(np.int64))
        if ids.max() < vocab:
            return ids
    raise ValueError("token ids out of range for both uint32 and uint16")


@torch.no_grad()
def collect(model, ids, batch=2):
    """Hidden states after loop 1 and after the coda, plus the model's own top-3."""
    n_pre, n_core, n_coda = len(model.prelude), len(model.core.layers), len(model.coda)
    want = {"loop1": n_pre + n_core - 1, "final": n_pre + 2 * n_core + n_coda - 1}
    state, got = {"p": -1}, {k: [] for k in want}

    def pre(m, args, kwargs):
        state["p"] += 1

    def post(m, args, kwargs, out):
        h = out[0] if isinstance(out, tuple) else out
        for k, p in want.items():
            if state["p"] == p:
                got[k].append(h.to(torch.bfloat16))

    hooks = []
    for b in list(model.prelude) + list(model.core.layers) + list(model.coda):
        hooks.append(b.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(b.register_forward_hook(post, with_kwargs=True))

    own = []
    for i in range(0, len(ids), batch):
        state["p"] = -1
        out = model(ids[i : i + batch].cuda())
        logits = (
            out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
        )
        assert state["p"] == want["final"], f"ran {state['p'] + 1} passes"
        own.append(logits.float().topk(3, dim=-1).indices)
    for h in hooks:
        h.remove()
    return {k: torch.cat(v) for k, v in got.items()}, torch.cat(own)


class Probe(torch.nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.A = torch.nn.Parameter(torch.eye(d, device="cuda"))
            self.b = torch.nn.Parameter(torch.zeros(d, device="cuda"))
        else:
            self.W1 = torch.nn.Linear(d, d, device="cuda")
            self.W2 = torch.nn.Linear(d, d, device="cuda")
            torch.nn.init.zeros_(self.W2.weight)
            torch.nn.init.zeros_(self.W2.bias)

    def forward(self, h):
        if self.kind == "linear":
            return h @ self.A.T + self.b
        return h + self.W2(F.silu(self.W1(h)))


def make_head(model):
    """The model's own ending, frozen, in fp32: lm_head(norm(z))."""
    g = model.norm.weight.detach().float()
    W = model.lm_head.weight.detach().float()
    eps = model.norm.eps or 1e-6
    return lambda z: F.rms_norm(z, (z.shape[-1],), g, eps) @ W.T


@torch.no_grad()
def accuracy(probe, head, X, Y, chunk=4096):
    hit1 = hit3 = 0
    for i in range(0, len(X), chunk):
        top = head(probe(X[i : i + chunk].float())).topk(3, dim=-1).indices
        y = Y[i : i + chunk, None]
        hit1 += (top[:, :1] == y).sum().item()
        hit3 += (top == y).any(-1).sum().item()
    return hit1 / len(X), hit3 / len(X)


def train_probe(head, Xtr, Ytr, Xva, Yva, kind, args):
    p = Probe(Xtr.shape[-1], kind)
    opt = torch.optim.AdamW(p.parameters(), lr=args.lr, weight_decay=0.0)
    best = accuracy(p, head, Xva, Yva)[1]  # identity start
    best_state = {k: t.detach().clone() for k, t in p.state_dict().items()}
    for step in range(1, args.steps + 1):
        i = torch.randint(0, len(Xtr), (args.batch,), device=Xtr.device)
        loss = F.cross_entropy(head(p(Xtr[i].float())), Ytr[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0:
            v = accuracy(p, head, Xva, Yva)[1]
            if v > best:
                best, best_state = v, {k: t.detach().clone() for k, t in p.state_dict().items()}
    p.load_state_dict(best_state)
    return p


def table_top3(a, b, V):
    """For each token a, the 3 tokens b that most often go with it (train counts)."""
    uk, cnt = torch.unique(a * V + b, return_counts=True)
    ua, ub = uk // V, uk % V
    order = torch.argsort(ua.double() * 1e9 - cnt.double())  # by a, then most common first
    ua, ub = ua[order], ub[order]
    _, size = torch.unique_consecutive(ua, return_counts=True)
    start = torch.repeat_interleave(torch.cumsum(size, 0) - size, size)
    rank = torch.arange(len(ua), device=ua.device) - start
    keep = rank < 3
    table = torch.full((V, 3), -1, dtype=torch.long, device=a.device)
    table[ua[keep], rank[keep]] = ub[keep]
    return table


def hit3(table, a, y):
    return (table[a] == y[:, None]).any(-1).float().mean().item()


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_checkpoint(args.ckpt).eval()
    V = model.embed_tokens.num_embeddings
    n = args.train_seqs + args.val_seqs + args.test_seqs
    ids = load_tokens(args.corpus, n * args.seq_len, V).view(n, args.seq_len)
    hidden, own = collect(model, ids)
    head = make_head(model)

    T, max_o = args.seq_len, max(OFFSETS)
    a, b = args.train_seqs, args.train_seqs + args.val_seqs
    split = {"tr": slice(0, a), "va": slice(a, b), "te": slice(b, n)}
    ids = ids.cuda()

    def toks(s, o):  # token at t+o for positions t < T - max_o
        return ids[split[s], o : T - max_o + o].reshape(-1)

    def hid(site, s):
        return hidden[site][split[s], : T - max_o].reshape(-1, hidden[site].shape[-1])

    cur_tr, cur_te = toks("tr", 0), toks("te", 0)
    pred_te = own[split["te"], : T - max_o, 0].reshape(-1)  # model's top-1 next token
    y1 = toks("te", 1)
    own_te = own[split["te"], : T - max_o].reshape(-1, 3)
    m1 = (own_te[:, 0] == y1).float().mean().item()
    m3 = (own_te == y1[:, None]).any(-1).float().mean().item()
    common = torch.bincount(toks("tr", 1), minlength=V).topk(3).indices

    identity = Probe(hidden["final"].shape[-1], "linear").requires_grad_(False)
    print(f"\nmodel's own next-token accuracy: top1 {m1:.3f}  top3 {m3:.3f}")
    print(
        f"{'site':6} {'o':>2} | {'lens@3':>6} | {'lin@1':>6} {'lin@3':>6} | "
        f"{'mlp@1':>6} {'mlp@3':>6} | {'uni@3':>6} {'ctx@3':>6}"
    )
    rows = []
    for site in ("loop1", "final"):
        for o in OFFSETS:
            Xtr, Xva, Xte = hid(site, "tr"), hid(site, "va"), hid(site, "te")
            Ytr, Yva, Yte = toks("tr", o), toks("va", o), toks("te", o)
            _, l3 = accuracy(identity, head, Xte, Yte)
            lin = accuracy(train_probe(head, Xtr, Ytr, Xva, Yva, "linear", args), head, Xte, Yte)
            mlp = accuracy(train_probe(head, Xtr, Ytr, Xva, Yva, "mlp", args), head, Xte, Yte)
            uni = (Yte[:, None] == common).any(-1).float().mean().item()
            ctx = hit3(table_top3(cur_tr, Ytr, V), cur_te, Yte)
            print(
                f"{site:6} {o:2d} | {l3:6.3f} | {lin[0]:6.3f} {lin[1]:6.3f} | "
                f"{mlp[0]:6.3f} {mlp[1]:6.3f} | {uni:6.3f} {ctx:6.3f}"
            )
            rows.append(
                dict(
                    site=site,
                    o=o,
                    lens3=l3,
                    lin1=lin[0],
                    lin3=lin[1],
                    mlp1=mlp[0],
                    mlp3=mlp[1],
                    uni3=uni,
                    ctx3=ctx,
                )
            )

    nxt = table_top3(toks("tr", 1), toks("tr", 2), V)  # what follows token t+1
    y2 = toks("te", 2)
    true_next, pred_next = hit3(nxt, toks("te", 1), y2), hit3(nxt, pred_te, y2)
    print(
        f"\nt+2 from 'what usually follows the next token':  "
        f"true next {true_next:.3f}   model's predicted next {pred_next:.3f}   (top-3)"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            dict(
                model_top1=m1,
                model_top3=m3,
                rows=rows,
                t2_true_next3=true_next,
                t2_pred_next3=pred_next,
            ),
            indent=1,
        )
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
