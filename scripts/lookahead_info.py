"""Phase 2, step 4a-2: is there information in the lookahead? (cache only, no model)

Among positions where the real next token is one of the donor's top-3 candidates,
can 'where each candidate leads' (next_lp) help pick the right one beyond the
donor's own ranking (cand_lp)?
  rule0  argmax cand_lp                       (no lookahead)
  beam   argmax cand_lp + next_lp             (2-step path probability)
  fit0   softmax(a*cand_lp + rank bias)       fitted, no lookahead
  fit1   softmax(a*cand_lp + b*next_lp + rank bias)   fitted, with lookahead
Fitted on training chunks, scored on the 64 held-out chunks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

FILES = (("cand", np.int32), ("cand_lp", np.float16), ("next", np.int32), ("next_lp", np.float16))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branches", default="/data/phase2/branches_v0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--train-chunks", type=int, default=2000)
    ap.add_argument("--eval-chunks", type=int, default=64)
    return ap.parse_args()


def load(args):
    meta = json.loads((Path(args.branches) / "meta.json").read_text())
    T, K, n = meta["seq_len"], meta["k"], meta["n_chunks"]
    br = {k: np.memmap(Path(args.branches) / f"{k}.bin", dtype=dt, mode="r", shape=(n, T, K))
          for k, dt in FILES}
    for dt in (np.uint32, np.uint16):
        tok = np.memmap(args.corpus, dtype=dt, mode="r")
        if int(np.asarray(tok[:1_000_000]).max()) < 49152:
            break
    return br, tok, T, n


def collect(br, tok, T, lo, hi):
    """Positions whose real next token is in the donor top-3: features, label, bucket."""
    cand = np.asarray(br["cand"][lo:hi, :-1]).astype(np.int64)            # (c, T-1, 3)
    clp = np.asarray(br["cand_lp"][lo:hi, :-1]).astype(np.float32)
    nlp = np.asarray(br["next_lp"][lo:hi, :-1]).astype(np.float32)
    y = np.asarray(tok[lo * T:hi * T]).astype(np.int64).reshape(hi - lo, T)[:, 1:]
    hit = cand == y[..., None]
    keep = hit.any(-1)
    return dict(clp=torch.from_numpy(clp[keep]), nlp=torch.from_numpy(nlp[keep]),
                label=torch.from_numpy(hit[keep].argmax(-1)))


def fit(feats, label):
    """Multinomial logistic over the 3 candidates: score_j = feats_j . w + bias_j."""
    w = torch.zeros(feats.shape[-1], requires_grad=True)
    bias = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([w, bias], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = Fn.cross_entropy(feats @ w + bias, label)
        loss.backward()
        return loss

    opt.step(closure)
    return lambda f: (f @ w + bias).detach()


def report(name, scores, d):
    pick = scores.argmax(-1)
    right = pick == d["label"]
    b = d["label"] != 0                                   # bucket B: donor's top-1 was wrong
    a = ~b
    nll = Fn.cross_entropy(scores, d["label"]).item() if scores.dtype.is_floating_point else float("nan")
    print(f"{name:6} | picks right {right.float().mean():.4f} | on B {right[b].float().mean():.4f} "
          f"| breaks A {(~right[a]).float().mean():.4f} | nll {nll:.4f}")


def main():
    args = parse()
    br, tok, T, n = load(args)
    tr = collect(br, tok, T, 0, args.train_chunks)
    te = collect(br, tok, T, n - args.eval_chunks, n)
    print(f"train positions {len(tr['label']):,}   eval positions {len(te['label']):,}   "
          f"(eval share where donor top-1 was wrong: {(te['label'] != 0).float().mean():.3f})\n")

    f0 = lambda d: d["clp"][..., None]
    f1 = lambda d: torch.stack([d["clp"], d["nlp"]], -1)
    m0, m1 = fit(f0(tr), tr["label"]), fit(f1(tr), tr["label"])

    report("rule0", te["clp"], te)
    report("beam", te["clp"] + te["nlp"], te)
    report("fit0", m0(f0(te)), te)
    report("fit1", m1(f1(te)), te)


if __name__ == "__main__":
    main()
