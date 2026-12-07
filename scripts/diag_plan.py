"""Phase 2, step 4a: is the plan actually used? (no training)

Evaluates trained checkpoints on the held-out cache chunks with correct, corrupted
and partial plans. All corruptions use only positions <= t (no leak). The control
never sees branch contents, so it must give the same loss for every variant except
'none' (sanity check). Bucket split: was the real next token the donor's top-1 (A),
in its top-3 but not first (B), or outside its top-3 (C)?
"""
import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sentinal.engine.load import load_checkpoint

FILES = (("cand", np.int32), ("cand_lp", np.float16), ("next", np.int32), ("next_lp", np.float16))
VARIANTS = ("none", "true", "other-chunk", "stale-1", "stale-8", "cand-only", "top1-only", "flat-conf")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+",
                    default=["/data/checkpoints/p0-sentinal", "/data/checkpoints/p0-control"])
    ap.add_argument("--branches", default="/data/phase2/branches_v0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--eval-chunks", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="/data/phase2/diag_plan.json")
    return ap.parse_args()


class Data:
    def __init__(self, args):
        meta = json.loads((Path(args.branches) / "meta.json").read_text())
        self.T, self.K, n = meta["seq_len"], meta["k"], meta["n_chunks"]
        shape = (n, self.T, self.K)
        self.br = {k: np.memmap(Path(args.branches) / f"{k}.bin", dtype=dt, mode="r", shape=shape)
                   for k, dt in FILES}
        for dt in (np.uint32, np.uint16):
            tok = np.memmap(args.corpus, dtype=dt, mode="r")
            if int(np.asarray(tok[:1_000_000]).max()) < 49152:
                self.tok = tok
                break
        self.eval_ids = np.arange(n - args.eval_chunks, n)
        self.device = args.device

    def batch(self, ids):
        T = self.T
        x = np.stack([np.asarray(self.tok[c * T:(c + 1) * T]) for c in ids]).astype(np.int64)
        b = {"x": torch.from_numpy(x).to(self.device)}
        for k, dt in FILES:
            a = torch.from_numpy(np.stack([np.asarray(self.br[k][c]) for c in ids]))
            b[k] = (a.long() if dt == np.int32 else a.float()).to(self.device)
        return b


def branches(b):
    return {k: b[k] for k in ("cand", "cand_lp", "next", "next_lp")}


def shifted(br, s):
    """Branches from s positions earlier; the first s positions get no plan."""
    out = {k: torch.roll(v, shifts=s, dims=1) for k, v in br.items()}
    keep = torch.ones_like(br["cand"], dtype=torch.bool)
    keep[:, :s] = False
    return out, keep


def make_plan(variant, b, other):
    br = branches(b)
    if variant == "none":
        return br, torch.zeros_like(b["cand"], dtype=torch.bool)
    if variant == "true":
        return br, None
    if variant == "other-chunk":
        return branches(other), None
    if variant == "stale-1":
        return shifted(br, 1)
    if variant == "stale-8":
        return shifted(br, 8)
    if variant == "cand-only":
        return dict(br, next=other["next"], next_lp=other["next_lp"]), None
    if variant == "top1-only":
        keep = torch.zeros_like(b["cand"], dtype=torch.bool)
        keep[..., 0] = True
        return br, keep
    if variant == "flat-conf":
        return dict(br, cand_lp=torch.full_like(br["cand_lp"], -math.log(3)),
                    next_lp=torch.zeros_like(br["next_lp"])), None
    raise ValueError(variant)


@torch.no_grad()
def token_ce(model, b, plan, keep):
    out = model(b["x"], plan=plan, plan_keep=keep)
    V = out["logits"].shape[-1]
    ce = F.cross_entropy(out["logits"][:, :-1].float().reshape(-1, V), b["x"][:, 1:].reshape(-1),
                         reduction="none")
    return ce.view(b["x"].shape[0], -1)                              # (B, T-1)


def run(ckpt, data, args):
    model = load_checkpoint(ckpt, args.device).eval()
    ids = data.eval_ids
    other_ids = np.roll(ids, len(ids) // 2)                          # an unrelated chunk for each chunk
    ces = {v: [] for v in VARIANTS}
    bucket = []
    for i in range(0, len(ids), args.batch):
        b = data.batch(ids[i:i + args.batch])
        other = data.batch(other_ids[i:i + args.batch])
        for v in VARIANTS:
            plan, keep = make_plan(v, b, other)
            ces[v].append(token_ce(model, b, plan, keep).cpu())
        y = b["x"][:, 1:]
        cand = b["cand"][:, :-1]
        top1 = cand[..., 0] == y
        in3 = (cand == y[..., None]).any(-1)
        bucket.append(torch.where(top1, 0, torch.where(in3, 1, 2)).cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ces = {v: torch.cat(c).flatten() for v, c in ces.items()}
    return ces, torch.cat(bucket).flatten()


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = True
    data = Data(args)
    results = {}
    for ckpt in args.ckpts:
        name = Path(ckpt).name
        ces, bucket = run(ckpt, data, args)
        base = ces["none"].mean().item()
        true_gain = base - ces["true"].mean().item()
        print(f"\n== {name}   (base {base:.4f} nats/token)")
        print(f"{'variant':12} {'CE':>8} {'gain':>8} {'% of true gain':>15}")
        rows = {}
        for v in VARIANTS:
            ce = ces[v].mean().item()
            gain = base - ce
            share = gain / true_gain if abs(true_gain) > 1e-9 else float("nan")
            print(f"{v:12} {ce:8.4f} {gain:+8.4f} {share:15.0%}")
            rows[v] = dict(ce=ce, gain=gain)
        print(f"\n{'bucket':34} {'share':>6} {'base CE':>8} {'plan CE':>8} {'gain':>8}")
        names = ("A: donor top-1 was right", "B: in donor top-3, not first", "C: not in donor top-3")
        for k, label in enumerate(names):
            m = bucket == k
            b_ce, p_ce = ces["none"][m].mean().item(), ces["true"][m].mean().item()
            print(f"{label:34} {m.float().mean().item():6.1%} {b_ce:8.4f} {p_ce:8.4f} {b_ce - p_ce:+8.4f}")
            rows[f"bucket_{'ABC'[k]}"] = dict(share=m.float().mean().item(), base=b_ce, plan=p_ce)
        results[name] = rows
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
