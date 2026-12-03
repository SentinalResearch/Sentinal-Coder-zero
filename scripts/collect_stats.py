"""Collect donor calibration stats for the transplant, optionally with FIM-formatted files.

    python scripts/collect_stats.py --fim-rate 0.5 --out calib_stats_fim.pt

Uses only the first 90% of calibration files (same split as trim_vocab.py), so the
held-out files used for bpb stay plain and unseen.
"""

import argparse
import random

from sentinal import paths
from sentinal.data.calib import FIM_PREFIX, fim_transform, read_calib
from sentinal.donors import load_donor
from sentinal.transplant.calibrate import collect, make_chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="calib_stats_fim.pt")
    args = ap.parse_args()

    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    fit = texts[: int(0.9 * len(texts))]
    rng = random.Random(args.seed)
    fit = [fim_transform(t, rng, args.fim_rate) for t in fit]
    n_fim = sum(t.startswith(FIM_PREFIX) for t in fit)
    print(f"{len(fit)} calibration files, {n_fim} in FIM format ({n_fim / len(fit):.0%})")

    donor, tok = load_donor(args.donor, device="cuda:0")

    # the special-token strings must become ONE token each, or the stats see garbage
    for probe in ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"):
        enc = tok.encode(probe)
        ids = enc.ids if hasattr(enc, "ids") else enc
        assert len(ids) == 1, f"{probe} became {len(ids)} tokens: special tokens not recognized"

    stats = collect(donor, make_chunks(tok, fit, max_seqs=args.max_seqs))
    out = paths.TRANSPLANT / args.donor / args.out
    stats.save(out)
    print("->", out)


if __name__ == "__main__":
    main()
