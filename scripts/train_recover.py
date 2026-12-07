"""Sentinal-Coder-0, run 1: recover a sparse Sentinal (MoE top-k + TEAL) from the dense model.

Teacher: dense c0w-day0, frozen, on --teacher-device. Student: the same weights with TEAL
thresholds always on (SENTINAL_SPARSITY at load) and MoE experts annealed 8 -> --final-k.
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
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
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
    return round(8 - (8 - args.final_k) * min(1.0, step / a))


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
def evaluate(student, teacher, data, eval_ids, args):
    ce = kl = agree = n = 0.0
    T = args.seq_len
    for c in eval_ids:
        x = torch.from_numpy(np.asarray(data[c * T:(c + 1) * T]).astype(np.int64))[None].to(args.device)
        t_v, t_i = teacher_top(teacher, x, args.topn, args.device)
        s = student(x)["logits"].float()
        ce += F.cross_entropy(s[0, :-1], x[0, 1:], reduction="sum").item()
        kl += kd_loss(s, t_v, t_i, reduction="none").sum().item()
        agree += (s.argmax(-1) == t_i[..., 0]).sum().item()
        n += T
    return ce / (n - len(eval_ids)), kl / n, agree / n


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
    (out / "train_meta.json").write_text(json.dumps(dict(sparsity=args.sparsity, top_k=k), indent=1))
    print(f"  saved {out}  (evaluate with SENTINAL_SPARSITY='{args.sparsity}')")


def main():
    args = parse()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    assert not os.environ.get("SENTINAL_SPARSITY"), "unset SENTINAL_SPARSITY (the teacher must be dense)"

    teacher = load_checkpoint(args.init, args.teacher_device).eval()
    teacher.mtp = None
    teacher.requires_grad_(False)

    if args.sparsity:
        os.environ["SENTINAL_SPARSITY"] = args.sparsity
    try:
        student = load_checkpoint(args.init, args.device)
    finally:
        os.environ.pop("SENTINAL_SPARSITY", None)
    mtp, student.mtp = student.mtp, None          # not trained in this run; restored when saving
    student.train()
    use_checkpointing(student)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = AdamW8bit(params, lr=args.lr, weight_decay=0.0, bf16_stochastic_round=True)

    T = args.seq_len
    data = load_corpus(args.corpus, student.embed_tokens.num_embeddings)
    n_chunks = len(data) // T
    eval_ids = np.arange(n_chunks - args.eval_chunks, n_chunks)
    order = np.random.default_rng(args.seed).permutation(n_chunks - args.eval_chunks)
    per_step = args.batch * args.accum
    total = int(args.tokens) // (T * per_step)
    order = np.tile(order, math.ceil(total * per_step / len(order)))[: total * per_step]
    print(f"{total} optimizer steps x {per_step} x {T} tokens; experts 8 -> {args.final_k} "
          f"over {int(args.anneal * total)} steps; TEAL '{args.sparsity}'")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(args.out) / "log.csv", "w", newline="")
    log = csv.writer(logf)
    log.writerow(["step", "k", "kd", "ce", "lr", "eval_ce", "eval_kl", "agree"])

    k = 8
    e = evaluate(student, teacher, data, eval_ids, args)
    print(f"step 0 (k=8): eval CE {e[0]:.4f}  KL {e[1]:.4f}  agreement with teacher {e[2]:.3f}")
    t0, run, seen = time.time(), np.zeros(2), 0
    kd_m = ce_m = float("nan") 
    for step in range(1, total + 1):
        new_k = k_at(step, total, args)
        if new_k != k:
            k = new_k
            student.set_top_k(k, rescale=False)
            print(f"  -> {k} experts per token")
        for micro in range(args.accum):
            ids = order[seen:seen + args.batch]
            seen += args.batch
            x = torch.from_numpy(np.stack([np.asarray(data[c * T:(c + 1) * T]) for c in ids])
                                 .astype(np.int64)).to(args.device)
            t_v, t_i = teacher_top(teacher, x, args.topn, args.device)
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
        for moe in student.moe_layers():                 # keep experts evenly used
            moe.update_balance_bias(moe.pop_load())

        if step % 50 == 0:
            rate = step / (time.time() - t0)
            kd_m, ce_m = run / 50
            run[:] = 0
            print(f"step {step}/{total}  k={k}  kd {kd_m:.4f}  ce {ce_m:.4f}  lr {lr:.1e}  "
                  f"{rate * per_step * T / 1e3:.1f}k tok/s  ETA {(total - step) / rate / 60:.0f} min")
        if step % args.eval_every == 0 or step == total:
            e = evaluate(student, teacher, data, eval_ids, args)
            print(f"  eval: CE {e[0]:.4f}  KL {e[1]:.4f}  agreement with teacher {e[2]:.3f}")
            log.writerow([step, k, f"{kd_m:.4f}", f"{ce_m:.4f}", f"{lr:.2e}", f"{e[0]:.4f}", f"{e[1]:.4f}", f"{e[2]:.4f}"])
            logf.flush()
        if step % args.save_every == 0 or step == total:
            save(student, mtp, args, k, f"step{step}" if step < total else "final")
    print("done")


if __name__ == "__main__":
    main()
