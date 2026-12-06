"""Generate EvalPlus samples for the donors or a Sentinal checkpoint.

Run:  python scripts/gen_evalplus.py --donors Qwen2.5-Coder-0.5B --device cuda:0
      python scripts/gen_evalplus.py --ckpt /data/checkpoints/kdB-final --datasets humaneval mbpp
Then score in Docker (command printed at the end).
"""

import argparse
from pathlib import Path

from sentinal import paths
from sentinal.eval.completer import HFCompleter
from sentinal.eval.evalplus_gen import generate_samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors", nargs="+", default=["Qwen2.5-Coder-0.5B", "Qwen2.5-Coder-1.5B"])
    ap.add_argument("--datasets", nargs="+", default=["humaneval", "mbpp"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--ckpt", default=None, help="Sentinal checkpoint folder: use our engine instead of HF"
    )
    args = ap.parse_args()

    root = paths.RUNS / "evalplus_ours"
    root.mkdir(parents=True, exist_ok=True)

    if args.ckpt:
        from sentinal.eval.completer import EngineCompleter
        from sentinal.eval.evalplus_gen import STOPS

        tok_path = paths.TRANSPLANT / "Qwen2.5-Coder-1.5B-vocab49152" / "tokenizer.json"
        runs = [
            (
                Path(args.ckpt).name,
                lambda: EngineCompleter(
                    args.ckpt, str(tok_path), fast=True, stop_strings=tuple(STOPS)
                ),
            )
        ]
    else:
        runs = [(d, lambda d=d: HFCompleter(d)) for d in args.donors]

    for name, make in runs:
        completer = make()
        for ds in args.datasets:
            out = root / f"{name}_{ds}.jsonl"
            n = generate_samples(completer, ds, out, limit=args.limit)
            print(f"{name} {ds}: {n} samples -> {out}")
            print(
                f"  score: docker run --rm -v {root}:/app ganler/evalplus:latest "
                f"evalplus.evaluate --dataset {ds} --samples /app/{out.name}"
            )
        completer.unload()


if __name__ == "__main__":
    main()
