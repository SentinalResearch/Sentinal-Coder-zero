"""Imitate v2: training-free correction for top-k inference (expert down weights + optional router refit).

For every core layer and loop, in execution order (loop 0: layers 0..n-1, then loop 1, ...):
  teacher = the same checkpoint with all of the loop's experts and exactly uniform mixing (= dense donor)
  student = the checkpoint at top-k (helper + k-1 routed), every earlier layer/loop already corrected
  target for the student's FFN output on its OWN input x_s:
        local  = teacher FFN applied to x_s (what all experts would add)
        stream = teacher residual after this FFN - student residual before it
        target = local + carry * (stream - local)       carry 0 = local fit, 1 = full stream match
  1. down: the FFN output is linear in the loop's expert down weights -> ridge solve, pulled toward the
     current weights, ridge picked on held-out calibration batches.
  2. router (--router): with the new down weights, find per token the routed experts that best
     reproduce the target (the oracle choice), fit the routed rows of the router to pick them with a
     clear margin (ridge on centred 0/1 targets, gap set by --router-scale), then re-solve the down
     weights under the new routing. Kept only if the held-out error beats step 1.
Untouched: gate/up, helper, attention, prelude/coda, loop/balance biases.

Speed: hidden states are cached on the CPU at the current layer (student, its post-attention
residual, and teacher), so every unit runs one layer instead of the whole prefix again.
RAM: ~3 GB per cache per 1M calibration tokens (~9 GB at the default).

  python scripts/imitate_topk.py --ckpt /data/checkpoints/c0w-rebuilt --out /data/checkpoints/c0w-imitate2-k3 \
      --calib /data/calib_v1/calib.bin --eval /data/calib_v1/eval.bin --k 3 --router --device cuda:0
  smoke: add --calib-chunks 32 --eval-chunks 16 --max-units 2
"""
import argparse
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from sentinal.engine.load import load_checkpoint


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-rebuilt")
    ap.add_argument("--out", default="/data/checkpoints/c0w-imitate2-k3")
    ap.add_argument("--calib", default="/data/calib_v1/calib.bin")
    ap.add_argument("--eval", default="/data/calib_v1/eval.bin")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--k", type=int, default=3, help="experts per token, helper included")
    ap.add_argument("--calib-chunks", type=int, default=1024, help="1024 x 1024 = ~1M tokens")
    ap.add_argument("--eval-chunks", type=int, default=119)
    ap.add_argument("--batch", type=int, default=4, help="chunks per forward")
    ap.add_argument("--val-frac", type=float, default=0.1, help="calibration batches held out to pick ridges")
    ap.add_argument("--carry", type=float, default=0.5, help="0 = local fit only, 1 = match the teacher's stream")
    ap.add_argument("--ridges", default="1e-4,1e-3,1e-2,1e-1,1", help="relative to mean diag of the Gram matrix")
    ap.add_argument("--router", action="store_true", help="also refit the routed rows of the router")
    ap.add_argument("--router-scale", type=float, default=1.0, help="logit gap between chosen and not chosen")
    ap.add_argument("--max-units", type=int, default=None, help="fit only the first N layer/loop units (smoke)")
    ap.add_argument("--cache-dir", default=None,
                    help="keep the hidden-state caches in files here instead of pinned RAM (~14 GB per run): "
                         "lets two runs share the machine; the OS page cache keeps them fast")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


# ----------------------------------------------------------------------------- data
def load_corpus(path, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        if int(np.asarray(data[:1_000_000]).max()) < vocab:
            return data
    raise ValueError(f"cannot tell the dtype of {path}")


def batches(data, n_chunks, T, B, dev):
    total = len(data) // T
    ids = np.linspace(0, total - 1, min(n_chunks, total)).astype(int)   # spread over the whole file
    for s in range(0, len(ids), B):
        rows = [np.asarray(data[c * T:(c + 1) * T]).astype(np.int64) for c in ids[s:s + B]]
        yield torch.from_numpy(np.stack(rows)).to(dev)


PIN = True   # pinned host memory is faster to copy from, but ~14 GB per run (off with --cache-dir)


def to_cpu(t):
    t = t.cpu()
    return t.pin_memory() if (PIN and torch.cuda.is_available()) else t


class Spill:
    """List-like cache whose entries live in files (one per slot) instead of RAM."""

    def __init__(self, root, name):
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def _path(self, b):
        return self.dir / f"{b}.safetensors"

    def append(self, t):
        self.n += 1
        self[self.n - 1] = t

    def __len__(self):
        return self.n

    def __setitem__(self, b, t):
        if t is None:
            self._path(b).unlink(missing_ok=True)
        else:
            save_file({"t": t.detach().cpu().contiguous()}, self._path(b))

    def __getitem__(self, b):
        return load_file(self._path(b))["t"]


# ----------------------------------------------------------------------------- MoE pieces
def own_experts(moe, n_loops):
    """Each loop's own experts (rebuilt models: loop_bias +10 on own, -10 on the other loop's)."""
    lb = moe.loop_bias.detach().float()
    assert (lb.max(0).values - lb.min(0).values).abs().max() > 0, \
        "experts are shared across loops (loop_bias is flat): this script assumes one expert set per loop"
    loop_of = lb.argmax(0).tolist()
    return [[e for e, l in enumerate(loop_of) if l == k] for k in range(n_loops)]


def act(ex, e, x):
    return (F.silu(F.linear(x, ex.gate[e])) * F.linear(x, ex.up[e])).float()


def route(moe, flat, loop_idx):
    """Same routing as MoE.forward (no routing memory): fp32 logits, bias on the pick only."""
    logits = moe.router(flat).float() + moe.loop_bias[loop_idx].float()
    probs = logits.softmax(-1)
    idx = torch.topk(logits + moe.balance_bias.float(), moe.top_k, dim=-1).indices
    w = probs.gather(-1, idx)
    return idx, w / w.sum(-1, keepdim=True) * moe.routed_scale


def shared_out(moe, flat):
    out = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
    for s in moe.shared:
        out += s(flat).float()
    return out


def dense_ffn(moe, flat, own):
    """All of the loop's experts, exactly uniform mixing (+ shared modules), fp32."""
    acc = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
    for e in own:
        acc += moe.experts.forward_one(e, flat).float()
    return shared_out(moe, flat) + acc / len(own)


def patch_teacher(model, own):
    """Teacher MoE = dense FFN of the loop (used by the full-model evaluation)."""
    for i, layer in enumerate(model.core.layers):
        moe = layer.moe

        def fwd(x, memory=None, loop_idx=0, moe=moe, i=i):
            B, T, D = x.shape
            flat = x.reshape(-1, D)
            probs = (moe.router(flat).float() + moe.loop_bias[loop_idx].float()).softmax(-1)
            return dense_ffn(moe, flat, own[i][loop_idx]).to(x.dtype).reshape(B, T, D), None, probs
        moe.forward = fwd


def features(ex, own, x, idx, w):
    """Z (N, len(own)*H): block j = w * act_j(x) where expert own[j] is kept, else 0; plus the
    fixed contribution of kept experts that are not this loop's own (normally none)."""
    N, H = x.shape[0], ex.down.shape[-1]
    pos = {e: j for j, e in enumerate(own)}
    Z = torch.zeros(N, len(own) * H, device=x.device, dtype=torch.float32)
    fixed = torch.zeros(N, x.shape[1], device=x.device, dtype=torch.float32)
    for slot in range(idx.shape[1]):
        col = idx[:, slot]
        for e in col.unique().tolist():
            tok = (col == e).nonzero().squeeze(1)
            if e in pos:
                j = pos[e]
                Z[tok, j * H:(j + 1) * H] = act(ex, e, x[tok]) * w[tok, slot, None]
            else:
                fixed[tok] += ex.forward_one(e, x[tok]).float() * w[tok, slot, None]
    return Z, fixed


# ----------------------------------------------------------------------------- ridge helpers
def new_acc(Fd, D, dev):
    return {s: dict(G=torch.zeros(Fd, Fd, device=dev, dtype=torch.float64),
                    C=torch.zeros(Fd, D, device=dev, dtype=torch.float64), rr=0.0, n=0) for s in ("fit", "val")}


def add(a, Z, R):
    a["G"] += (Z.T @ Z).double()
    a["C"] += (Z.T @ R).double()
    a["rr"] += float((R.double() ** 2).sum())
    a["n"] += Z.shape[0]


def err(W, a):
    """Sum of squared residuals of Z W - R, from the accumulated statistics."""
    return float((W * (a["G"] @ W)).sum() - 2 * (W * a["C"]).sum() + a["rr"])


def solve(a, lam, W0):
    """Ridge pulled toward W0: (G + lam s I) W = C + lam s W0."""
    n = a["G"].shape[0]
    scale = a["G"].diagonal().mean().clamp_min(1e-12)
    eye = torch.eye(n, device=a["G"].device, dtype=a["G"].dtype)
    return torch.linalg.solve(a["G"] + lam * scale * eye, a["C"] + lam * scale * W0)


def best_ridge(acc, W0, ridges):
    """Pick the ridge on the held-out batches; return (val error, ridge, W solved on all batches)."""
    trials = {lam: err(solve(acc["fit"], lam, W0), acc["val"]) for lam in ridges}
    lam, e = min(trials.items(), key=lambda kv: kv[1])
    both = dict(G=acc["fit"]["G"] + acc["val"]["G"], C=acc["fit"]["C"] + acc["val"]["C"])
    return e, lam, solve(both, lam, W0)


# ----------------------------------------------------------------------------- the fitter
class Imitator:
    def __init__(self, student, teacher, own, args, dev):
        self.s, self.t, self.own, self.a, self.dev = student, teacher, own, args, dev
        self.ridges = [float(r) for r in args.ridges.split(",")]
        T = args.seq_len
        dtype = student.embed_tokens.weight.dtype
        self.cos, self.sin = student.rope(torch.arange(T, device=dev), dtype)
        mk = (lambda n: Spill(args.cache_dir, n)) if args.cache_dir else (lambda n: [])
        self.xs, self.xt, self.xmid = mk("xs"), mk("xt"), mk("xmid")   # caches, one entry per batch
        with torch.no_grad():
            for ids in batches(args.calib_data, args.calib_chunks, T, args.batch, dev):
                x = student.embed_tokens(ids)
                for block in student.prelude:
                    x = block(x, self.cos, self.sin)
                self.xs.append(to_cpu(x))
                self.xt.append(to_cpu(x))
                self.xmid.append(None)
        n = len(self.xs)
        assert n >= 2, "need at least 2 calibration batches (one is held out)"
        every = max(2, min(round(1 / args.val_frac), n))
        self.split = ["val" if b % every == every - 1 else "fit" for b in range(n)]
        print(f"cached {n} batches ({n * args.batch * T:,} tokens) after the prelude")

    def gpu(self, t):
        return t.to(self.dev, non_blocking=True)

    def attn(self, layer, x, k):
        return x + layer.attn_for(k)(layer.input_layernorm(x), self.cos, self.sin, k)

    @torch.no_grad()
    def start_loop(self, k):
        for cache, model in ((self.xs, self.s), (self.xt, self.t)):
            emb = model.core.loop_emb[k]
            for b in range(len(cache)):
                cache[b] = to_cpu(self.gpu(cache[b]) + emb)

    @torch.no_grad()
    def targets(self, b, i, k, first):
        """Student FFN input X (N, D) and the regression target R (shared modules removed)."""
        ow = self.own[i][k]
        sl, tl_ = self.s.core.layers[i], self.t.core.layers[i]
        if first:   # advance the teacher one layer; cache the student's post-attention residual
            xt = self.attn(tl_, self.gpu(self.xt[b]), k)
            D = xt.shape[-1]
            Xt = tl_.post_attention_layernorm(xt).reshape(-1, D)
            self.xt[b] = to_cpu(xt + dense_ffn(tl_.moe, Xt, ow).to(xt.dtype).reshape(xt.shape))
            self.xmid[b] = to_cpu(self.attn(sl, self.gpu(self.xs[b]), k))
        xmid = self.gpu(self.xmid[b])
        D = xmid.shape[-1]
        X = sl.post_attention_layernorm(xmid).reshape(-1, D)
        local = dense_ffn(tl_.moe, X, ow)                     # original weights: the teacher is never edited
        stream = self.gpu(self.xt[b]).reshape(-1, D).float() - xmid.reshape(-1, D).float()
        R = local + self.a.carry * (stream - local) - shared_out(sl.moe, X)
        return X, R

    @torch.no_grad()
    def down_stats(self, i, k, first):
        moe, ow = self.s.core.layers[i].moe, self.own[i][k]
        ex = moe.experts
        acc = new_acc(len(ow) * ex.down.shape[-1], ex.down.shape[1], self.dev)
        for b in range(len(self.xs)):
            X, R = self.targets(b, i, k, first)
            idx, w = route(moe, X, k)
            Z, fixed = features(ex, ow, X, idx, w)
            add(acc[self.split[b]], Z, R - fixed)
        return acc

    def W0(self, i, k):
        ex = self.s.core.layers[i].moe.experts
        return torch.cat([ex.down[e].detach().float().T for e in self.own[i][k]]).double()

    @torch.no_grad()
    def set_down(self, i, k, W):
        ex = self.s.core.layers[i].moe.experts
        H = ex.down.shape[-1]
        for j, e in enumerate(self.own[i][k]):
            ex.down[e].copy_(W[j * H:(j + 1) * H].T.to(ex.down.dtype))

    @torch.no_grad()
    def refit_router(self, i, k):
        """Oracle routed set per token under the current down weights, then a ridge fit of the routed rows."""
        moe, ow = self.s.core.layers[i].moe, self.own[i][k]
        bb = moe.balance_bias.float()
        forced = [e for e in ow if bb[e] > bb[ow].median() + 1.0]           # the helper(s)
        routed = [e for e in ow if e not in forced]
        kr = moe.top_k - len(forced)
        assert 1 <= kr < len(routed), f"nothing to choose at k={moe.top_k}"
        combos = list(itertools.combinations(range(len(routed)), kr))
        M = torch.zeros(len(combos), len(routed), device=self.dev)
        for c, cmb in enumerate(combos):
            M[c, list(cmb)] = 1.0
        w_uni = moe.routed_scale / moe.top_k                                  # mixing at near-uniform routing
        D = moe.experts.down.shape[1]
        XtX = {s: torch.zeros(D, D, device=self.dev, dtype=torch.float64) for s in ("fit", "val")}
        XtS = {s: torch.zeros(D, len(routed), device=self.dev, dtype=torch.float64) for s in ("fit", "val")}
        held, old_hit, n_val = [], 0.0, 0
        for b in range(len(self.xs)):
            X, R = self.targets(b, i, k, False)
            r0 = R.clone()
            for e in forced:
                r0 -= w_uni * moe.experts.forward_one(e, X).float()
            C = torch.stack([w_uni * moe.experts.forward_one(e, X).float() for e in routed], 1)   # (N, nR, D)
            dots = torch.einsum("nd,ned->ne", r0, C)
            gram = torch.einsum("ned,nfd->nef", C, C)
            cost = -2 * dots @ M.T + torch.einsum("ce,nef,cf->nc", M, gram, M)
            oracle = M[cost.argmin(1)]                                       # (N, nR) 0/1
            S = (oracle - kr / len(routed)) * 2 * self.a.router_scale        # centred targets
            s = self.split[b]
            Xf = X.float()
            XtX[s] += (Xf.T @ Xf).double()
            XtS[s] += (Xf.T @ S).double()
            if s == "val":
                idx, _ = route(moe, X, k)
                pick = torch.stack([(idx == e).any(1).float() for e in routed], 1)
                old_hit += float((pick * oracle).sum())
                n_val += oracle.shape[0] * kr
                held.append((Xf, oracle))
            del C, gram

        def recall(Wr):
            hit = 0.0
            for Xf, oracle in held:
                top = (Xf @ Wr.float().T).topk(kr, dim=1).indices
                hit += float(oracle.gather(1, top).sum())
            return hit / n_val

        eye = torch.eye(D, device=self.dev, dtype=torch.float64)
        best = None
        for lam in self.ridges:
            Wr = torch.linalg.solve(XtX["fit"] + lam * XtX["fit"].diagonal().mean() * eye, XtS["fit"]).T
            r = recall(Wr)
            if best is None or r > best[0]:
                best = (r, lam)
        lam = best[1]
        A = XtX["fit"] + XtX["val"]
        Wr = torch.linalg.solve(A + lam * A.diagonal().mean() * eye, XtS["fit"] + XtS["val"]).T
        old_rows = moe.router.weight.data[routed].clone()
        moe.router.weight.data[routed] = Wr.to(moe.router.weight.dtype)
        return dict(oracle_recall_old=old_hit / n_val, oracle_recall_new=best[0], router_ridge=lam), routed, old_rows

    @torch.no_grad()
    def advance_student(self, i, k):
        layer = self.s.core.layers[i]
        for b in range(len(self.xs)):
            xmid = self.gpu(self.xmid[b])
            y, _, _ = layer.moe(layer.post_attention_layernorm(xmid), None, k)
            self.xs[b] = to_cpu(xmid + y)
            self.xmid[b] = None

    def fit_unit(self, k, i):
        W0 = self.W0(i, k)
        acc = self.down_stats(i, k, first=True)
        rr = acc["val"]["rr"]
        base = err(W0, acc["val"])
        e1, lam1, W1 = best_ridge(acc, W0, self.ridges)
        rep = dict(unit=f"loop{k}/layer{i}", val_rel_err_before=base / rr, ridge=lam1)
        if e1 >= base:
            rep.update(val_rel_err_down=base / rr, val_rel_err_after=base / rr, kept="old")
            self.advance_student(i, k)
            return rep
        self.set_down(i, k, W1)
        rep.update(val_rel_err_down=e1 / rr, val_rel_err_after=e1 / rr, kept="down")
        if self.a.router:
            moe = self.s.core.layers[i].moe
            info, routed, old_rows = self.refit_router(i, k)
            rep.update(info)
            acc2 = self.down_stats(i, k, first=False)
            e2, lam2, W2 = best_ridge(acc2, W0, self.ridges)
            if e2 / acc2["val"]["rr"] < e1 / rr:
                self.set_down(i, k, W2)
                rep.update(val_rel_err_after=e2 / acc2["val"]["rr"], kept="down+router", ridge=lam2)
            else:
                moe.router.weight.data[routed] = old_rows                    # the router did not help here
        self.advance_student(i, k)
        return rep


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(student, teacher, args, dev):
    agree = n = 0
    ce_s = ce_t = kl = 0.0
    for x in batches(args.eval_data, args.eval_chunks, args.seq_len, max(1, args.batch // 2), dev):
        lt = teacher(x)["logits"].float()[:, :-1]
        ls = student(x)["logits"].float()[:, :-1]
        y = x[:, 1:].reshape(-1)
        V = lt.shape[-1]
        agree += int((lt.argmax(-1) == ls.argmax(-1)).sum())
        n += y.numel()
        lpt, lps = lt.reshape(-1, V).log_softmax(-1), ls.reshape(-1, V).log_softmax(-1)
        ce_t += float(F.nll_loss(lpt, y, reduction="sum"))
        ce_s += float(F.nll_loss(lps, y, reduction="sum"))
        kl += float(F.kl_div(lps, lpt, log_target=True, reduction="sum"))
        del lt, ls, lpt, lps
    return dict(agreement=agree / n, ce_student=ce_s / n, ce_teacher=ce_t / n, kl=kl / n, tokens=n)


def show(tag, r):
    print(f"{tag}: agreement {r['agreement']:.4f}  CE student {r['ce_student']:.4f}  "
          f"teacher {r['ce_teacher']:.4f}  KL {r['kl']:.4f}  ({r['tokens']:,} eval tokens)")


def main():
    args = parse()
    assert not os.environ.get("SENTINAL_SPARSITY"), "unset SENTINAL_SPARSITY: the teacher must be exact"
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    global PIN
    PIN = args.cache_dir is None
    teacher = load_checkpoint(args.ckpt, args.device).eval()
    student = load_checkpoint(args.ckpt, args.device).eval()
    for m in (teacher, student):
        m.mtp = None                                     # not needed here; the saved file keeps it
        for p in m.parameters():
            p.requires_grad_(False)
    assert not any(l.moe.routing_memory for l in student.core.layers), "routing memory is not supported"
    student.set_top_k(args.k, rescale=False)             # as gen_lookahead --top-k: kept experts keep 1/8 each
    n_loops, n_core = student.cfg.max_loops, len(student.core.layers)
    own = [own_experts(l.moe, n_loops) for l in student.core.layers]
    patch_teacher(teacher, own)
    print(f"{n_core} core layers x {n_loops} loops, own experts per loop {[len(o) for o in own[0]]}, "
          f"hidden per expert {student.core.layers[0].moe.experts.down.shape[-1]}, top-k {args.k}, "
          f"router refit {'on' if args.router else 'off'}")

    vocab = student.cfg.vocab_size
    args.calib_data, args.eval_data = load_corpus(args.calib, vocab), load_corpus(args.eval, vocab)
    before = evaluate(student, teacher, args, dev)
    show("before", before)

    imi = Imitator(student, teacher, own, args, dev)
    units = [(k, i) for k in range(n_loops) for i in range(n_core)][:args.max_units]
    reports, t0 = [], time.time()
    for u, (k, i) in enumerate(units):
        if i == 0:
            imi.start_loop(k)
        rep = imi.fit_unit(k, i)
        reports.append(rep)
        extra = (f"  router recall {rep['oracle_recall_old']:.3f} -> {rep['oracle_recall_new']:.3f}"
                 if "oracle_recall_old" in rep else "")
        print(f"[{u + 1}/{len(units)}] {rep['unit']}: held-out error {rep['val_rel_err_before']:.4f} -> "
              f"{rep['val_rel_err_down']:.4f} (down) -> {rep['val_rel_err_after']:.4f}  kept {rep['kept']}"
              f"{extra}  {(time.time() - t0) / 60:.1f} min")

    after = evaluate(student, teacher, args, dev)
    show("after ", after)
    if args.cache_dir:
        shutil.rmtree(args.cache_dir, ignore_errors=True)

    out = Path(args.out)
    shutil.copytree(args.ckpt, out)                      # config, tokenizer, Q.pt, ... unchanged
    sd = load_file(out / "model.safetensors")
    for i, layer in enumerate(student.core.layers):
        for name, t in (("experts.down", layer.moe.experts.down), ("router.weight", layer.moe.router.weight)):
            key = f"core.layers.{i}.moe.{name}"
            assert key in sd, f"{key} not in the checkpoint"
            sd[key] = t.detach().to(sd[key].dtype).cpu().contiguous()
    save_file(sd, out / "model.safetensors")
    (out / "imitate_log.json").write_text(json.dumps(
        dict(args={k: v for k, v in vars(args).items() if not k.endswith("_data")},
             before=before, after=after, units=reports), indent=1))
    print(f"saved {out} (experts.down{' + router' if args.router else ''} changed; run it at --top-k {args.k})")


if __name__ == "__main__":
    main()
