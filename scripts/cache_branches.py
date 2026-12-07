"""Phase 2, step 2: cache the donor's branches (top-3 next tokens + where each leads).

For every position t of every chunk:
  cand[t, j]  = donor's j-th best guess for token t+1          (j = 0..2)
  next[t, j]  = donor's greedy token after cand[t, j]          (position t+2)
  *_lp        = their log-probs (for soft plans later)
Built ONLY from the prefix 0..t (no leak): one normal pass, then one 'tree' pass in which
each candidate is appended at position t+1 and may see the real tokens 0..t and itself.
The donor is c0w-day0: it computes what Qwen computes and already uses our vocabulary.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from sentinal.engine.load import load_checkpoint

K = 3  # branches per position


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--out", default="/data/phase2/branches_v0")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--start", type=int, default=0, help="first chunk (for splitting across GPUs)")
    ap.add_argument("--end", type=int, default=None, help="last chunk, exclusive")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--check", action="store_true", help="run 4 chunks, print the checks, write nothing"
    )
    return ap.parse_args()


def load_corpus(path, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        if int(np.asarray(data[:1_000_000]).max()) < vocab:
            return data
    raise ValueError("token ids out of range for both uint32 and uint16")


def tree_layout(T, device):
    """Positions and mask for [real 0..T-1 | candidates (t, j) at position t+1]."""
    n = T * (1 + K)
    pos = torch.cat([torch.arange(T), (torch.arange(T) + 1).repeat_interleave(K)]).to(device)
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    mask[:T, :T] = torch.ones(T, T, dtype=torch.bool, device=device).tril()  # real: causal
    t_of = torch.arange(T * K, device=device) // K
    mask[T:, :T] = torch.arange(T, device=device)[None, :] <= t_of[:, None]  # branch: real 0..t
    idx = torch.arange(T, n, device=device)
    mask[idx, idx] = True  # ... and itself
    return pos, mask


@torch.no_grad()
def branches(model, x, pos, mask):
    """x: (1, T) real tokens. Returns cand, cand_lp, nxt, nxt_lp (each (T, K)) and checks."""
    T = x.shape[1]
    lp1 = model(x)["logits"][0].float().log_softmax(-1)  # (T, V)
    cand_lp, cand = lp1.topk(K, dim=-1)  # (T, K)

    tree = torch.cat([x[0], cand.reshape(-1)])[None]
    logits2 = model(tree, positions=pos, attn_mask=mask)["logits"][0]
    real2 = logits2[:T].float().log_softmax(-1)
    nxt_lp, nxt = logits2[T:].float().log_softmax(-1).view(T, K, -1).max(-1)

    # check 1: the real part of the tree pass equals the normal pass
    real_agree = (real2.argmax(-1) == lp1.argmax(-1)).float().mean().item()
    # check 2: a branch whose candidate IS the real next token must predict what the
    # real sequence predicts at t+1 (same prefix, same token, same position)
    true_next = x[0, 1:]  # token t+1, t < T-1
    hit = cand[:-1] == true_next[:, None]  # (T-1, K)
    ref = lp1[1:].argmax(-1)[:, None].expand(-1, K)
    branch_agree = (nxt[:-1][hit] == ref[hit]).float().mean().item() if hit.any() else float("nan")
    checks = dict(real_agree=real_agree, branch_agree=branch_agree, n_hit=int(hit.sum()))
    return cand, cand_lp, nxt, nxt_lp, checks


def open_arrays(out, n_chunks, T, meta):
    out.mkdir(parents=True, exist_ok=True)
    spec = {"cand": np.int32, "cand_lp": np.float16, "next": np.int32, "next_lp": np.float16}
    arrays = {}
    for name, dt in spec.items():
        f = out / f"{name}.bin"
        mode = "r+" if f.exists() else "w+"
        arrays[name] = np.memmap(f, dtype=dt, mode=mode, shape=(n_chunks, T, K))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return arrays


def main():
    args = parse()
    assert not os.environ.get("SENTINAL_SPARSITY") and not os.environ.get("SENTINAL_SHARE"), (
        "unset SENTINAL_SPARSITY / SENTINAL_SHARE: the donor must be exact"
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_checkpoint(args.ckpt, args.device).eval()
    vocab = model.embed_tokens.num_embeddings
    data = load_corpus(args.corpus, vocab)
    T = args.seq_len
    n_chunks = min(args.tokens, len(data)) // T
    pos, mask = tree_layout(T, args.device)

    start, end = args.start, min(args.end or n_chunks, n_chunks)
    if args.check:
        end = start + 4
    else:
        meta = dict(
            ckpt=args.ckpt,
            corpus=args.corpus,
            seq_len=T,
            k=K,
            n_chunks=n_chunks,
            layout="chunk c = corpus tokens [c*T, (c+1)*T); arrays (n_chunks, T, K)",
        )
        arrays = open_arrays(Path(args.out), n_chunks, T, meta)
        print(f"files ready in {args.out}: {n_chunks} chunks; this process does {start}..{end}")

    t0, sums = time.time(), {"real_agree": 0.0, "branch_agree": 0.0}
    for c in range(start, end):
        x = torch.from_numpy(np.asarray(data[c * T : (c + 1) * T]).astype(np.int64))[None].to(
            args.device
        )
        cand, cand_lp, nxt, nxt_lp, chk = branches(model, x, pos, mask)
        for k in sums:
            sums[k] += chk[k]
        if args.check:
            print(
                f"chunk {c}: real_agree {chk['real_agree']:.4f}  branch_agree {chk['branch_agree']:.4f}"
                f"  ({chk['n_hit']} branches matched the real next token)"
            )
            continue
        arrays["cand"][c] = cand.cpu().numpy()
        arrays["cand_lp"][c] = cand_lp.cpu().numpy()
        arrays["next"][c] = nxt.cpu().numpy()
        arrays["next_lp"][c] = nxt_lp.cpu().numpy()
        done = c - start + 1
        if done % 50 == 0 or c == end - 1:
            rate = done / (time.time() - t0)
            print(
                f"chunk {c + 1}/{end}  {rate * T / 1e3:.1f}k tok/s  ETA {(end - c - 1) / rate / 60:.0f} min  "
                f"checks: real {sums['real_agree'] / done:.4f} branch {sums['branch_agree'] / done:.4f}"
            )
    if not args.check:
        for a in arrays.values():
            a.flush()
        print("done")


if __name__ == "__main__":
    main()
