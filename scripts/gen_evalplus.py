"""Generate EvalPlus samples for the donors with our own harness (batched, SDPA).

Run:  python scripts/gen_evalplus.py --donors Qwen2.5-Coder-0.5B --device cuda:0
Then score in Docker (command printed at the end).
"""

import argparse

from sentinal import paths
from sentinal.eval.completer import HFCompleter
from sentinal.eval.evalplus_gen import generate_samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors", nargs="+", default=["Qwen2.5-Coder-0.5B", "Qwen2.5-Coder-1.5B"])
    ap.add_argument("--datasets", nargs="+", default=["humaneval", "mbpp"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    root = paths.RUNS / "evalplus_ours"
    for donor in args.donors:
        c = HFCompleter(donor, device=args.device)
        for ds in args.datasets:
            out = root / f"{donor}_{ds}.jsonl"
            n = generate_samples(c, ds, out, limit=args.limit)
            print(f"{donor} {ds}: {n} samples -> {out}")
            print(
                f"  score: docker run --rm -v {root}:/app ganler/evalplus:latest "
                f"evalplus.evaluate --dataset {ds} --samples /app/{out.name}"
            )
        c.unload()


if __name__ == "__main__":
    main()
