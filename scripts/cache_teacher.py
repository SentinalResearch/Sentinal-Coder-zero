"""Precompute the teacher's top-K next-token log-probs for every fixed chunk of the corpus.
One process per GPU, each on its own half of the chunks (no GPU-to-GPU traffic):

    CUDA_VISIBLE_DEVICES=0 python scripts/cache_teacher.py --part 0 --parts 2 &
    CUDA_VISIBLE_DEVICES=1 python scripts/cache_teacher.py --part 1 --parts 2 &
    wait
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap

from sentinal import paths
from sentinal.train.teacher import Teacher


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--corpus", default=str(paths.DATA_ROOT / "fit" / "corpus_v0_student.bin"))
    ap.add_argument("--out", default=str(paths.DATA_ROOT / "kd" / "teacher_top64"))
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--parts", type=int, default=2)
    args = ap.parse_args()

    corpus = np.memmap(args.corpus, dtype=np.uint32, mode="r")
    n = len(corpus) // args.seq  # fixed, non-overlapping chunks
    lo, hi = args.part * n // args.parts, (args.part + 1) * n // args.parts
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vals = open_memmap(
        out / f"vals_{args.part}.npy",
        mode="w+",
        dtype=np.float16,
        shape=(hi - lo, args.seq, args.topk),
    )
    idx = open_memmap(
        out / f"idx_{args.part}.npy",
        mode="w+",
        dtype=np.uint16,
        shape=(hi - lo, args.seq, args.topk),
    )

    vocab_dir = paths.TRANSPLANT / f"{args.donor}-vocab49152"
    teacher = Teacher(args.donor, torch.load(vocab_dir / "kept_old_ids.pt"), "cuda:0")
    t0, mass, done = time.time(), 0.0, 0
    for b0 in range(lo, hi, args.batch):
        b1 = min(hi, b0 + args.batch)
        ids = torch.from_numpy(
            np.stack([corpus[c * args.seq : (c + 1) * args.seq] for c in range(b0, b1)]).astype(
                np.int64
            )
        ).cuda()
        logits = teacher.logits(ids)  # (B, T, 49152) bf16
        for r in range(b1 - b0):
            v, i = logits[r].float().log_softmax(-1).topk(args.topk, -1)
            vals[b0 - lo + r] = v.half().cpu().numpy()
            idx[b0 - lo + r] = i.to(torch.int32).cpu().numpy().astype(np.uint16)
            mass += v.exp().sum(-1).mean().item()
        done += b1 - b0
        if (b0 - lo) // args.batch % 100 == 0:
            print(
                f"part {args.part}: {done}/{hi - lo} chunks, {done * args.seq / (time.time() - t0) / 1000:.1f}k tok/s, "
                f"top-{args.topk} mass {mass / done:.4f}",
                flush=True,
            )
    vals.flush()
    idx.flush()
    (out / f"meta_{args.part}.json").write_text(
        json.dumps(
            {
                "lo": lo,
                "hi": hi,
                "n_chunks": n,
                "seq": args.seq,
                "topk": args.topk,
                "corpus": args.corpus,
                "mean_topk_mass": mass / max(1, done),
            },
            indent=2,
        )
    )
    print(f"part {args.part} done: {done} chunks in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
