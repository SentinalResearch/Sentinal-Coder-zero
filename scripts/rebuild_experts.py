"""Stage 1-2 of the Sentinal rebuild (training-free).

For every core layer and loop (one donor FFN of 8960 neurons):
  1. stats: each neuron's contribution |a_j| * ||down_j|| per token; 'fires' = top 30% of the token
  2. helper: the most frequently firing neurons -> a shared expert, always selected
  3. experts: the rest clustered into balanced experts by co-firing (balanced k-means)
  4. router: least squares from the FFN input to each expert's contribution size; scaled tiny so
     it only picks experts (mixing weights stay uniform, so 8 experts = the dense model exactly)
     + memory test: does loop 1's expert usage help loop 2's router?
  5. rebuild the expert weights, router and helper in place; evaluate agreement with dense at
     k = 8 (exactness) and small k, against the old contiguous slices; save the checkpoint.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from sentinal.engine.load import load_checkpoint


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--out", default="/data/checkpoints/c0w-rebuilt")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--stats-chunks", type=int, default=8)
    ap.add_argument("--fit-chunks", type=int, default=32)
    ap.add_argument("--eval-chunks", type=int, default=32)
    ap.add_argument("--no-shared", action="store_true", help="no helper expert")
    ap.add_argument("--fire", type=float, default=0.3, help="fraction of neurons counted as firing per token")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--eps", type=float, default=1e-3, help="router scale: picks experts, keeps weights uniform")
    ap.add_argument("--ks", default="2,3,4")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def load_corpus(path, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        if int(np.asarray(data[:1_000_000]).max()) < vocab:
            return data
    raise ValueError("corpus dtype")


def chunk(data, c, T, dev):
    return torch.from_numpy(np.asarray(data[c * T:(c + 1) * T]).astype(np.int64))[None].to(dev)


def loop_experts(moe):
    loop_of = moe.loop_bias.argmax(0).tolist()
    return [[e for e, l in enumerate(loop_of) if l == k] for k in range(moe.loop_bias.shape[0])]


def ffn(ex, E):
    """One loop's whole FFN: gate/up (8960, D), down (D, 8960), and each neuron's down-column norm."""
    D = ex.gate.shape[-1]
    G = ex.gate[E].reshape(-1, D).detach().clone()
    U = ex.up[E].reshape(-1, D).detach().clone()
    Dn = ex.down[E].permute(1, 0, 2).reshape(D, -1).detach().clone()
    return G, U, Dn, Dn.float().norm(dim=0)


def run(model, data, ids, T, dev, on_ffn):
    """Forward chunks; on_ffn(layer, loop, x (N, D)) sees every core FFN input."""
    hooks = []
    for i, c in enumerate(model.core.layers):
        def pre(m, args, kwargs, i=i):
            loop = args[2] if len(args) > 2 else kwargs.get("loop_idx", 0)
            on_ffn(i, loop, args[0].reshape(-1, args[0].shape[-1]))
        hooks.append(c.moe.register_forward_pre_hook(pre, with_kwargs=True))
    with torch.no_grad():
        for c in ids:
            model(chunk(data, c, T, dev))
    for h in hooks:
        h.remove()


def balanced_kmeans(P, m, iters, gen):
    """Cluster rows of P (neurons x tokens) into m equal-size groups by cosine similarity."""
    n, size = P.shape[0], P.shape[0] // m
    C = P[torch.randperm(n, generator=gen)[:m]].clone()
    assign = None
    for _ in range(iters):
        S = P @ C.T                                            # (n, m)
        top2 = S.topk(2, dim=1).values
        order = (top2[:, 0] - top2[:, 1]).argsort(descending=True).tolist()   # most decided first
        pref = S.argsort(dim=1, descending=True).tolist()
        cap, assign = [size] * m, torch.empty(n, dtype=torch.long)
        for j in order:
            for k in pref[j]:
                if cap[k] > 0:
                    assign[j], cap[k] = k, cap[k] - 1
                    break
        C = F.normalize(torch.stack([P[assign == k].mean(0) for k in range(m)]), dim=1)
    return assign


def ridge(XtX, XtY, lam):
    D = XtX.shape[0]
    reg = lam * XtX.diagonal().mean() * torch.eye(D, dtype=XtX.dtype, device=XtX.device)
    return torch.linalg.solve(XtX + reg, XtY)


def recall(pred, true, k):
    """Share of the truly biggest k experts that the router's top k catches, and the mass it captures."""
    tp, pp = true.topk(k, dim=1).indices, pred.topk(k, dim=1).indices
    hit = (pp[:, :, None] == tp[:, None, :]).any(-1).float().mean().item()
    mass = (true.gather(1, pp).sum(1) / true.gather(1, tp).sum(1)).mean().item()
    return hit, mass


@torch.no_grad()
def predict(model, data, ids, T, dev):
    tops, ces = [], []
    for c in ids:
        x = chunk(data, c, T, dev)
        lg = model(x)["logits"][0, :-1].float()
        tops.append(lg.argmax(-1).cpu())
        ces.append(F.cross_entropy(lg, x[0, 1:], reduction="none").cpu())
    return torch.cat(tops), torch.cat(ces)


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = True
    gen = torch.Generator().manual_seed(args.seed)
    dev, T = args.device, 1024
    model = load_checkpoint(args.ckpt, dev).eval()
    mtp, model.mtp = model.mtp, None
    data = load_corpus(args.corpus, model.embed_tokens.num_embeddings)
    n = len(data) // T
    eval_ids = list(range(n - args.eval_chunks, n))
    stats_ids = list(range(args.stats_chunks))
    fit_ids = list(range(args.stats_chunks, args.stats_chunks + args.fit_chunks))
    held_ids = list(range(args.stats_chunks + args.fit_chunks, args.stats_chunks + args.fit_chunks + 4))
    ks = [int(k) for k in args.ks.split(",")]
    shared = not args.no_shared

    # ---- reference: dense, and the old contiguous slices at small k
    ref_top, ref_ce = predict(model, data, eval_ids, T, dev)
    print(f"dense: CE {ref_ce.mean():.4f}")
    rows = []
    for k in ks:
        model.set_top_k(k, rescale=False)
        top, ce = predict(model, data, eval_ids, T, dev)
        rows.append(("contiguous", k, (top == ref_top).float().mean().item(), ce.mean().item()))
    model.set_top_k(8, rescale=False)

    W = {}
    for i, c in enumerate(model.core.layers):
        for l, E in enumerate(loop_experts(c.moe)):
            W[(i, l)] = ffn(c.moe.experts, E)

    # ---- 1. who fires
    fires = {}

    def stats_hook(i, l, x):
        G, U, Dn, dn = W[(i, l)]
        a = F.silu(x @ G.T) * (x @ U.T)
        imp = a.float().abs() * dn
        kth = imp.kthvalue(int((1 - args.fire) * imp.shape[1]), dim=1, keepdim=True).values
        fires.setdefault((i, l), []).append((imp > kth).cpu())

    run(model, data, stats_ids, T, dev, stats_hook)

    # ---- 2-3. helper + co-firing experts
    groups, dense_frac = {}, []
    for key, f in fires.items():
        f = torch.cat(f).float()                              # (tokens, 8960)
        freq = f.mean(0)
        dense_frac.append((freq > 0.5).float().mean().item())
        size = f.shape[1] // 8
        if shared:
            helper = freq.topk(size).indices
            rest = torch.ones(f.shape[1], dtype=torch.bool)
            rest[helper] = False
            rest = rest.nonzero().squeeze(1)
        else:
            helper, rest = None, torch.arange(f.shape[1])
        P = F.normalize((f[:, rest] - freq[rest]).T, dim=1)  # centred firing pattern per neuron
        m = 7 if shared else 8
        assign = balanced_kmeans(P, m, args.iters, gen)
        g = [rest[assign == k] for k in range(m)]
        groups[key] = ([helper] if shared else []) + g
    print(f"neurons firing in >50% of tokens: {np.mean(dense_frac):.1%} on average (SwiGLU's 'always on' part)")

    # ---- 4. router fit (+ memory test for loop 2)
    D = model.embed_tokens.weight.shape[1]
    acc = {key: [torch.zeros(D, D, device=dev, dtype=torch.float64),
                 torch.zeros(D, 8, device=dev, dtype=torch.float64)] for key in W}
    acc_mem = {i: [torch.zeros(D + 8, D + 8, device=dev, dtype=torch.float64),
                   torch.zeros(D + 8, 8, device=dev, dtype=torch.float64)] for i in range(len(model.core.layers))}
    held, last_mass, phase = {}, {}, {"fit": True}

    def mass_of(i, l, x):
        G, U, Dn, _ = W[(i, l)]
        a = F.silu(x @ G.T) * (x @ U.T)
        return torch.stack([(a[:, g] @ Dn[:, g].T).float().norm(dim=1) for g in groups[(i, l)]], 1)

    def fit_hook(i, l, x):
        y = mass_of(i, l, x)
        xd = x.double()
        if l == 0:
            last_mass[i] = y
        if phase["fit"]:
            acc[(i, l)][0] += xd.T @ xd
            acc[(i, l)][1] += xd.T @ y.double()
            if l == 1:
                z = torch.cat([xd, last_mass[i].double() / (last_mass[i].double().std() + 1e-6)], 1)
                acc_mem[i][0] += z.T @ z
                acc_mem[i][1] += z.T @ y.double()
        else:
            held.setdefault((i, l), []).append((x.float().cpu(), y.cpu(), last_mass[i].cpu()))

    run(model, data, fit_ids, T, dev, fit_hook)
    phase["fit"] = False
    run(model, data, held_ids, T, dev, fit_hook)

    first = 1 if shared else 0                                 # routed slots only
    routers, rec, rec_mem = {}, {k: [] for k in (1, 2, 3)}, {k: [] for k in (1, 2, 3)}
    for key, (XtX, XtY) in acc.items():
        Wf = ridge(XtX, XtY, args.ridge).float().cpu()          # (D, 8)
        X = torch.cat([h[0] for h in held[key]])
        Y = torch.cat([h[1] for h in held[key]])
        pred = X @ Wf
        routers[key] = Wf / (pred[:, first:].std() + 1e-6)
        for k in rec:
            rec[k].append(recall(pred[:, first:], Y[:, first:], k))
        if key[1] == 1:
            Wm = ridge(*acc_mem[key[0]], args.ridge).float().cpu()
            M = torch.cat([h[2] for h in held[key]])
            Z = torch.cat([X, M / (M.std() + 1e-6)], 1)
            pm = Z @ Wm
            for k in rec_mem:
                rec_mem[k].append((recall(pred[:, first:], Y[:, first:], k), recall(pm[:, first:], Y[:, first:], k)))
    print("\nrouter (held-out): catches the truly biggest routed experts")
    for k in rec:
        h, mshare = np.mean([r[0] for r in rec[k]]), np.mean([r[1] for r in rec[k]])
        print(f"  top-{k} routed: recall {h:.3f}  mass captured {mshare:.3f}   (random recall {k / (8 - first):.3f})")
    print("memory test, loop 2 only (x only -> x + loop-1 expert usage):")
    for k in rec_mem:
        a = np.mean([r[0][0] for r in rec_mem[k]])
        b = np.mean([r[1][0] for r in rec_mem[k]])
        print(f"  top-{k} routed recall: {a:.3f} -> {b:.3f}")

    # ---- 5. rebuild in place, evaluate, save
    with torch.no_grad():
        for i, c in enumerate(model.core.layers):
            moe, ex = c.moe, c.moe.experts
            moe.balance_bias.zero_()
            for l, E in enumerate(loop_experts(moe)):
                G, U, Dn, _ = W[(i, l)]
                for s, idx in enumerate(groups[(i, l)]):
                    e = E[s]
                    ex.gate.data[e] = G[idx]
                    ex.up.data[e] = U[idx]
                    ex.down.data[e] = Dn[:, idx]
                    moe.router.weight.data[e] = (args.eps * routers[(i, l)][:, s]).to(moe.router.weight.dtype).to(dev)
                if shared:
                    moe.router.weight.data[E[0]] = 0
                    moe.balance_bias[E[0]] = 15.0            # helper: always picked, weight unchanged

    top, ce = predict(model, data, eval_ids, T, dev)
    print(f"\nrebuilt at 8 experts: agreement with dense {(top == ref_top).float().mean():.4f}  (must be ~1.0)")
    for k in ks:
        model.set_top_k(k, rescale=False)
        top, ce = predict(model, data, eval_ids, T, dev)
        rows.append(("rebuilt" + (" +helper" if shared else ""), k, (top == ref_top).float().mean().item(), ce.mean().item()))
    model.set_top_k(8, rescale=False)

    print(f"\n{'experts':18} {'k':>2} {'agreement':>10} {'CE':>8}   (dense CE {ref_ce.mean():.4f})")
    for name, k, ag, c in rows:
        print(f"{name:18} {k:2d} {ag:10.3f} {c:8.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.mtp = mtp
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    shutil.copy(Path(args.ckpt) / "config.yaml", out / "config.yaml")
    (out / "rebuild.json").write_text(json.dumps(dict(shared=shared, fire=args.fire, eps=args.eps,
                                                      results=rows), indent=1))
    print(f"saved {out} (top_k 8 in config; use set_top_k / train_recover --init {out})")


if __name__ == "__main__":
    main()
