"""Sentinal-Coder-0, run 1: recover a sparse Sentinal (MoE top-k + TEAL) from the dense model.

Teacher: dense (default --init, or --teacher), frozen, either live on --teacher-device or read from a
--teacher-cache of precomputed top-n log-probs (then no teacher is loaded; build it with --build-cache).
Student: --init, optionally with TEAL thresholds always on (SENTINAL_SPARSITY at load), experts per
token annealed --start-k -> --final-k. --train moe updates only the experts and the router.
Loss: KL to the teacher's top-n (renormalised) + --ce x CE on the real next token.
Training with the skips on teaches the model to stop relying on what it skips.
Eval: student CE, KL to teacher, top-1 agreement with the teacher (= recovery, and the
acceptance rate if the student is later used as a drafter).
Saved checkpoints have top_k baked in (routed scale folded into the expert down weights);
evaluate them with the same SENTINAL_SPARSITY set.
"""
import argparse
import csv
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from torchao.optim import AdamW8bit

from sentinal.engine.load import load_checkpoint


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--out", default="/data/checkpoints/r1-k4-teal30")
    ap.add_argument("--teacher", default=None, help="teacher checkpoint (default: --init)")
    ap.add_argument("--teacher-cache", default=None,
                    help="dir with vals_P.npy/idx_P.npy/meta_P.json (+ eval_vals/eval_idx.npy): no live teacher")
    ap.add_argument("--build-cache", action="store_true",
                    help="write --teacher-cache from the teacher (this --part of --parts) and exit")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--cache-tokens", type=float, default=1e9, help="--build-cache: tokens of the corpus to cover")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin",
                    help="a token .bin file, or a build_corpus.py output dir (train_*.bin, eval.bin, meta.json)")
    ap.add_argument("--start-k", type=int, default=8, help="experts per token at step 0 (then annealed to --final-k)")
    ap.add_argument("--train", choices=["all", "moe"], default="all",
                    help="moe = only the routed experts and the router (everything else frozen)")
    ap.add_argument("--balance-rate", type=float, default=0.0,
                    help="step of the expert-load balance bias (0 = bias stays as loaded)")
    ap.add_argument("--sparsity", default="qkv=0.3,gu=0.3,down=0.3", help="'' = no TEAL")
    ap.add_argument("--final-k", type=int, default=4)
    ap.add_argument("--anneal", type=float, default=0.25, help="fraction of steps to go from 8 to final-k experts")
    ap.add_argument("--tokens", type=float, default=40e6)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--ce", type=float, default=0.1)
    ap.add_argument("--topn", type=int, default=64)
    ap.add_argument("--eval-chunks", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--resume-every", type=int, default=500,
                    help="optimizer steps between resume points (<out>/resume.pt, overwritten atomically); 0 = off")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/resume.pt if it exists (same --init/--seed/--tokens/data as the first run)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--teacher-device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def load_corpus(path, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        if int(np.asarray(data[:1_000_000]).max()) < vocab:
            return data
    raise ValueError("corpus dtype")


class Corpus:
    """Fixed chunks of T tokens: train chunks 0..n_train-1 and eval chunks 0..n_eval-1.

    A .bin file (old layout): the last --eval-chunks chunks are eval. A directory from
    build_corpus.py: train_*.bin in order, eval from eval.bin."""

    def __init__(self, path, T, vocab, n_eval):
        self.T, p = T, Path(path)
        if p.is_dir():
            meta = json.loads((p / "meta.json").read_text())
            assert meta["seq_len"] == T, f"corpus seq_len {meta['seq_len']} != --seq-len {T}"
            self.files = [np.memmap(p / s["file"], dtype=np.uint16, mode="r").reshape(-1, T)
                          for s in meta["train"]["shards"]]
            ev = np.memmap(p / "eval.bin", dtype=np.uint16, mode="r").reshape(-1, T)
            self.eval_rows = ev[:n_eval]
        else:
            data = load_corpus(p, vocab)
            rows = data[: len(data) // T * T].reshape(-1, T)
            self.files, self.eval_rows = [rows[:-n_eval]], rows[-n_eval:]
        self.offs = np.concatenate([[0], np.cumsum([len(f) for f in self.files])])
        self.n_train, self.n_eval = int(self.offs[-1]), len(self.eval_rows)

    def train(self, i):
        f = int(np.searchsorted(self.offs, i, side="right")) - 1
        return np.asarray(self.files[f][i - self.offs[f]])

    def batch(self, ids):
        return torch.from_numpy(np.stack([self.train(c) for c in ids]).astype(np.int64))

    def eval_batch(self, j):
        return torch.from_numpy(np.asarray(self.eval_rows[j]).astype(np.int64))[None]


class TeacherCache:
    """Top-n log-probs written by --build-cache, for train chunks [lo, hi) of each part and the eval chunks."""

    def __init__(self, d):
        d = Path(d)
        self.parts = []
        for m in sorted(d.glob("meta_*.json")):
            meta = json.loads(m.read_text())
            tag = m.stem.split("_")[1]
            self.parts.append((meta["lo"], meta["hi"], np.load(d / f"vals_{tag}.npy", mmap_mode="r"),
                               np.load(d / f"idx_{tag}.npy", mmap_mode="r")))
            self.meta = meta
        assert self.parts, f"no meta_*.json in {d}"
        self.parts.sort(key=lambda t: t[0])
        self.eval = (np.load(d / "eval_vals.npy", mmap_mode="r"), np.load(d / "eval_idx.npy", mmap_mode="r")) \
            if (d / "eval_vals.npy").exists() else None
        self.topk = self.meta["topk"]

    def chunks(self):
        return np.concatenate([np.arange(lo, hi) for lo, hi, _, _ in self.parts])

    def get(self, ids, n, dev):
        v, i = [], []
        for c in ids:
            lo, hi, vals, idx = next(p for p in self.parts if p[0] <= c < p[1])
            v.append(np.asarray(vals[c - lo, :, :n]))
            i.append(np.asarray(idx[c - lo, :, :n]))
        return (torch.from_numpy(np.stack(v)).float().to(dev),
                torch.from_numpy(np.stack(i).astype(np.int64)).to(dev))

    def get_eval(self, j, n, dev):
        v, i = self.eval
        return (torch.from_numpy(np.asarray(v[j:j + 1, :, :n])).float().to(dev),
                torch.from_numpy(np.asarray(i[j:j + 1, :, :n]).astype(np.int64)).to(dev))


def restore_fp32_balance_bias(model, ckpt):
    """load_checkpoint casts the whole model to bf16, which rounds the balance bias and makes 1e-3
    steps vanish. Reload it from the file and keep it fp32."""
    from safetensors import safe_open
    with safe_open(str(Path(ckpt) / "model.safetensors"), "pt", device="cpu") as f:
        for i, layer in enumerate(model.core.layers):
            key = f"core.layers.{i}.moe.balance_bias"
            dev = layer.moe.balance_bias.device
            layer.moe.balance_bias = f.get_tensor(key).to(dev).float() if key in f.keys() \
                else layer.moe.balance_bias.float()


def trainable_params(student, which):
    for n, p in student.named_parameters():
        p.requires_grad_(which == "all" or (".moe.experts." in n or ".moe.router." in n))
    ps = [p for p in student.parameters() if p.requires_grad]
    print(f"training {sum(p.numel() for p in ps) / 1e6:.1f}M of {student.num_params() / 1e6:.1f}M parameters ({which})")
    return ps


def use_checkpointing(model):
    """Recompute each block in the backward pass instead of storing its activations."""
    for b in list(model.prelude) + list(model.core.layers) + list(model.coda):
        f = b.forward
        b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(f)


@torch.no_grad()
def teacher_top(teacher, x, n, dev):
    lp = teacher(x.to(next(teacher.parameters()).device))["logits"].float().log_softmax(-1)
    v, i = lp.topk(n, dim=-1)
    return v.to(dev), i.to(dev)


def kd_loss(s_logits, t_v, t_i, reduction="mean"):
    """KL(teacher || student) on the teacher's top-n, teacher renormalised over those n."""
    s_lp = s_logits.float().log_softmax(-1).gather(-1, t_i)
    t_lp = t_v.log_softmax(-1)
    kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1)
    return kl.mean() if reduction == "mean" else kl


def k_at(step, total, args):
    a = max(1, int(args.anneal * total))
    return round(args.start_k - (args.start_k - args.final_k) * min(1.0, step / a))


def lr_at(step, total, args):
    if step < args.warmup:
        return args.lr * step / args.warmup
    p = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def set_lr(opt, lr):
    for g in opt.param_groups:
        if torch.is_tensor(g["lr"]):
            g["lr"].fill_(lr)
        else:
            g["lr"] = lr


@torch.no_grad()
def evaluate(student, teacher, corpus, cache, args):
    """Eval passes must not count towards the expert-load statistic that drives the balance bias."""
    moes = student.moe_layers()
    saved = [m.load_accum.clone() for m in moes]
    ce = kl = agree = n = 0.0
    T = args.seq_len
    for j in range(corpus.n_eval):
        x = corpus.eval_batch(j).to(args.device)
        t_v, t_i = cache.get_eval(j, args.topn, args.device) if cache else teacher_top(teacher, x, args.topn, args.device)
        s = student(x)["logits"].float()
        ce += F.cross_entropy(s[0, :-1], x[0, 1:], reduction="sum").item()
        kl += kd_loss(s, t_v, t_i, reduction="none").sum().item()
        agree += (s.argmax(-1) == t_i[..., 0]).sum().item()
        n += T
    for m, a in zip(moes, saved):
        m.load_accum.copy_(a)
    return ce / (n - corpus.n_eval), kl / n, agree / n


@torch.no_grad()
def build_cache(args):
    """Teacher top-n log-probs for train chunks [lo, hi) of this part, plus (part 0) the eval chunks."""
    teacher = load_checkpoint(args.teacher or args.init, args.device).eval()
    teacher.mtp = None
    T, out = args.seq_len, Path(args.teacher_cache)
    out.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(args.corpus, T, teacher.embed_tokens.num_embeddings, args.eval_chunks)
    n = min(corpus.n_train, int(args.cache_tokens) // T)
    lo, hi = args.part * n // args.parts, (args.part + 1) * n // args.parts
    tag, N = f"{args.part}", args.topn
    from numpy.lib.format import open_memmap

    def top(x):
        lp = teacher(x.to(args.device))["logits"].float().log_softmax(-1)
        v, i = lp.topk(N, -1)
        return v.half().cpu().numpy(), i.cpu().numpy().astype(np.uint16), v.exp().sum(-1).mean().item()

    if args.part == 0:
        ev = open_memmap(out / "eval_vals.npy", mode="w+", dtype=np.float16, shape=(corpus.n_eval, T, N))
        ei = open_memmap(out / "eval_idx.npy", mode="w+", dtype=np.uint16, shape=(corpus.n_eval, T, N))
        for j in range(corpus.n_eval):
            v, i, _ = top(corpus.eval_batch(j))
            ev[j], ei[j] = v[0], i[0]
        ev.flush(); ei.flush()
    vals = open_memmap(out / f"vals_{tag}.npy", mode="w+", dtype=np.float16, shape=(hi - lo, T, N))
    idx = open_memmap(out / f"idx_{tag}.npy", mode="w+", dtype=np.uint16, shape=(hi - lo, T, N))
    t0, mass, B = time.time(), 0.0, 4
    for a in range(lo, hi, B):
        ids = list(range(a, min(hi, a + B)))
        v, i, m = top(corpus.batch(ids))
        vals[a - lo:a - lo + len(ids)], idx[a - lo:a - lo + len(ids)] = v, i
        mass += m * len(ids)
        if ((a - lo) // B) % 100 == 0:
            d = a - lo + len(ids)
            print(f"part {args.part}: {d}/{hi - lo} chunks, {d * T / (time.time() - t0) / 1e3:.1f}k tok/s, "
                  f"top-{N} mass {mass / d:.4f}", flush=True)
    vals.flush(); idx.flush()
    (out / f"meta_{tag}.json").write_text(json.dumps(dict(
        lo=lo, hi=hi, n_chunks=n, seq=T, topk=N, corpus=args.corpus, teacher=args.teacher or args.init,
        mean_topk_mass=mass / max(1, hi - lo))))
    print(f"part {args.part} done: {hi - lo} chunks in {(time.time() - t0) / 60:.1f} min -> {out}")


def save(student, mtp, args, k, tag):
    """Full checkpoint with top_k baked in: the routed scale is folded into the expert down weights."""
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    student.mtp = mtp
    sd = dict(student.state_dict())
    student.mtp = None
    for i, layer in enumerate(student.core.layers):
        rs = layer.moe.routed_scale
        if rs != 1.0:
            key = f"core.layers.{i}.moe.experts.down"
            sd[key] = sd[key] * rs
    save_file({kk: v.contiguous() for kk, v in sd.items()}, str(out / "model.safetensors"))
    cfg = (Path(args.init) / "config.yaml").read_text()
    cfg, n_sub = re.subn(r"(?m)^top_k:\s*\d+", f"top_k: {k}", cfg)
    assert n_sub == 1, "could not find 'top_k:' in config.yaml"
    (out / "config.yaml").write_text(cfg)
    if (Path(args.init) / "Q.pt").exists():            # optional: only checkpoints built by build_c0_day0 have one
        shutil.copy(Path(args.init) / "Q.pt", out / "Q.pt")
    (out / "train_meta.json").write_text(json.dumps(dict(sparsity=args.sparsity, top_k=k, teacher=args.teacher or args.init, start_k=args.start_k, train=args.train, balance_rate=args.balance_rate), indent=1))
    print(f"  saved {out}  (evaluate with SENTINAL_SPARSITY='{args.sparsity}')")


RESUME_KEYS = ("init", "seed", "tokens", "seq_len", "batch", "accum", "lr", "warmup", "start_k", "final_k",
               "anneal", "train", "corpus", "teacher_cache", "sparsity", "ce", "topn")


def save_resume(student, params, opt, args, step, k, seen, run, kd_m, ce_m):
    """Everything needed to continue: trained tensors, balance bias, optimizer state, position in the data."""
    names = {id(p): n for n, p in student.named_parameters()}
    state = dict(
        step=step, k=k, seen=seen, run=run.copy(), kd_m=kd_m, ce_m=ce_m,
        cfg={a: getattr(args, a) for a in RESUME_KEYS},
        params={names[id(p)]: p.detach().cpu() for p in params},
        bias=[l.moe.balance_bias.detach().cpu() for l in student.core.layers],
        opt=opt.state_dict(), rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(args.device))
    path = Path(args.out) / "resume.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)                       # a crash mid-write leaves the previous resume point intact


def load_resume(student, params, opt, args):
    """Returns the saved state (after loading it into the model and optimizer), or None if there is none."""
    path = Path(args.out) / "resume.pt"
    if not path.exists():
        return None
    st = torch.load(path, map_location="cpu", weights_only=False)
    bad = {a: (st["cfg"][a], getattr(args, a)) for a in RESUME_KEYS if st["cfg"][a] != getattr(args, a)}
    assert not bad, f"{path} was written with different settings (saved, now): {bad}"
    named = dict(student.named_parameters())
    with torch.no_grad():
        for n, v in st["params"].items():
            named[n].copy_(v)
        for layer, b in zip(student.core.layers, st["bias"]):
            layer.moe.balance_bias.copy_(b.to(layer.moe.balance_bias.device))
    opt.load_state_dict(st["opt"])
    torch.set_rng_state(st["rng"])
    torch.cuda.set_rng_state(st["cuda_rng"], args.device)
    return st


def main():
    args = parse()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert not os.environ.get("SENTINAL_SPARSITY"), "unset SENTINAL_SPARSITY (the teacher must be dense)"
    if args.build_cache:
        assert args.teacher_cache, "--build-cache needs --teacher-cache <output dir>"
        return build_cache(args)

    cache = TeacherCache(args.teacher_cache) if args.teacher_cache else None
    teacher = None
    if cache:
        assert cache.topk >= args.topn, f"cache holds top-{cache.topk}, --topn is {args.topn}"
        assert cache.meta["seq"] == args.seq_len and cache.eval is not None, "cache seq/eval mismatch"
        print(f"teacher cache {args.teacher_cache}: {len(cache.chunks()):,} chunks of {cache.meta['teacher']}")
    else:
        teacher = load_checkpoint(args.teacher or args.init, args.teacher_device).eval()
        teacher.mtp = None
        teacher.requires_grad_(False)

    if args.sparsity:
        os.environ["SENTINAL_SPARSITY"] = args.sparsity
    try:
        student = load_checkpoint(args.init, args.device)
    finally:
        os.environ.pop("SENTINAL_SPARSITY", None)
    restore_fp32_balance_bias(student, args.init)
    if args.start_k != 8:
        student.set_top_k(args.start_k, rescale=False)
    mtp, student.mtp = student.mtp, None          # not trained in this run; restored when saving
    student.train()
    use_checkpointing(student)
    params = trainable_params(student, args.train)
    opt = AdamW8bit(params, lr=args.lr, weight_decay=0.0, bf16_stochastic_round=True)

    T = args.seq_len
    corpus = Corpus(args.corpus, T, student.embed_tokens.num_embeddings, args.eval_chunks)
    pool = cache.chunks() if cache else np.arange(corpus.n_train)
    pool = pool[pool < corpus.n_train]
    order = np.random.default_rng(args.seed).permutation(pool)
    per_step = args.batch * args.accum
    total = int(args.tokens) // (T * per_step)
    need = total * per_step
    if need > len(order):
        print(f"WARNING: {need:,} chunks wanted, {len(order):,} available: cycling through them")
    order = np.tile(order, math.ceil(need / len(order)))[:need]
    print(f"{total} optimizer steps x {per_step} x {T} tokens; experts {args.start_k} -> {args.final_k} "
          f"over {int(args.anneal * total)} steps; TEAL '{args.sparsity}'; balance-rate {args.balance_rate}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    st = load_resume(student, params, opt, args) if args.resume else None
    logf = open(Path(args.out) / "log.csv", "a" if st else "w", newline="")
    log = csv.writer(logf)
    k = args.start_k
    if st:
        step0, k, seen, run, kd_m, ce_m = st["step"], st["k"], st["seen"], st["run"], st["kd_m"], st["ce_m"]
        if k != 8:
            student.set_top_k(k, rescale=False)
        print(f"RESUMED from {Path(args.out) / 'resume.pt'} at step {step0}/{total} (k={k}, {seen} chunks seen)")
        del st
    else:
        log.writerow(["step", "k", "kd", "ce", "lr", "eval_ce", "eval_kl", "agree"])
        e = evaluate(student, teacher, corpus, cache, args)
        print(f"step 0 (k={k}): eval CE {e[0]:.4f}  KL {e[1]:.4f}  agreement with teacher {e[2]:.3f}")
        step0, run, seen, kd_m, ce_m = 0, np.zeros(2), 0, float("nan"), float("nan")
    for moe in student.moe_layers():                      # an eval must not leak into the load counter either
        moe.pop_load()
    t0 = time.time()
    for step in range(step0 + 1, total + 1):
        new_k = k_at(step, total, args)
        if new_k != k:
            k = new_k
            student.set_top_k(k, rescale=False)
            print(f"  -> {k} experts per token")
        for micro in range(args.accum):
            ids = order[seen:seen + args.batch]
            seen += args.batch
            x = corpus.batch(ids).to(args.device)
            t_v, t_i = cache.get(ids, args.topn, args.device) if cache else teacher_top(teacher, x, args.topn, args.device)
            logits = student(x)["logits"]
            kd = kd_loss(logits, t_v, t_i)
            ce = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            ((kd + args.ce * ce) / args.accum).backward()
            run += [kd.item() / args.accum, ce.item() / args.accum]
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        lr = lr_at(step, total, args)
        set_lr(opt, lr)
        opt.step()
        opt.zero_grad(set_to_none=True)
        for moe in student.moe_layers():                 # always reset the counter; the bias moves only if asked
            load = moe.pop_load()
            if args.balance_rate > 0:
                moe.update_balance_bias(load, args.balance_rate)

        if step % 50 == 0:
            rate = (step - step0) / (time.time() - t0)
            kd_m, ce_m = run / 50
            run[:] = 0
            print(f"step {step}/{total}  k={k}  kd {kd_m:.4f}  ce {ce_m:.4f}  lr {lr:.1e}  "
                  f"{rate * per_step * T / 1e3:.1f}k tok/s  ETA {(total - step) / rate / 60:.0f} min")
        if step % args.eval_every == 0 or step == total:
            e = evaluate(student, teacher, corpus, cache, args)
            print(f"  eval: CE {e[0]:.4f}  KL {e[1]:.4f}  agreement with teacher {e[2]:.3f}")
            log.writerow([step, k, f"{kd_m:.4f}", f"{ce_m:.4f}", f"{lr:.2e}", f"{e[0]:.4f}", f"{e[1]:.4f}", f"{e[2]:.4f}"])
            logf.flush()
        if step % args.save_every == 0 or step == total:
            save(student, mtp, args, k, f"step{step}" if step < total else "final")
        if args.resume_every and step % args.resume_every == 0 and step < total:
            save_resume(student, params, opt, args, step, k, seen, run, kd_m, ce_m)
    print("done")


if __name__ == "__main__":
    main()
