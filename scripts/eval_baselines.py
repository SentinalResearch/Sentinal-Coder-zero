"""Score the Qwen donors with our harness: FIM exact match + latency. Saves JSON per model.

Run:  python scripts/eval_baselines.py                       # both donors, full benchmark
      python scripts/eval_baselines.py --limit 50 --no-wandb # quick check
"""

import argparse
import json

from sentinal import paths
from sentinal.eval.completer import HFCompleter
from sentinal.eval.fim import run_fim_single_line
from sentinal.eval.latency import measure_latency
from sentinal.utils.tracking import Tracker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donors", nargs="+", default=["Qwen2.5-Coder-0.5B", "Qwen2.5-Coder-1.5B"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    out_dir = paths.RUNS / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    for donor in args.donors:
        tracker = Tracker(
            f"baseline-{donor}",
            config={"model": donor, "limit": args.limit},
            mode="disabled" if args.no_wandb else "online",
            group="baselines",
        )
        c = HFCompleter(donor)
        fim = run_fim_single_line(
            c, limit=args.limit, samples_path=out_dir / f"{donor}_fim_samples.jsonl"
        )
        lat = measure_latency(c)
        result = {"model": donor, **fim, **lat}
        (out_dir / f"{donor}.json").write_text(json.dumps(result, indent=2))
        tracker.summary(result)
        tracker.finish()
        print(
            f"{donor:22s} FIM EM {fim['exact_match']:.1%} (n={fim['n']}) | "
            f"TTFT {lat['ttft_ms']} ms | {lat['decode_tok_s']} tok/s"
        )
        c.unload()


if __name__ == "__main__":
    main()
