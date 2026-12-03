"""HumanEval single-line FIM exact match for a Sentinal checkpoint, through the engine.

python scripts/eval_fim_c0.py --limit 50     # quick look
python scripts/eval_fim_c0.py                # full set, ~5 min
"""

import argparse
import json

from sentinal import paths
from sentinal.eval.completer import EngineCompleter
from sentinal.eval.fim import run_fim_single_line

BASELINES = {"Qwen2.5-Coder-0.5B": 0.624, "Qwen2.5-Coder-1.5B": 0.691}  # our harness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--vocab-size", type=int, default=49152)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    tok_path = paths.TRANSPLANT / f"{args.donor}-vocab{args.vocab_size}" / "tokenizer.json"
    comp = EngineCompleter(args.ckpt, str(tok_path), stop_on_newline=True)
    samples = paths.RUNS / "eval" / f"{comp.name}_fim_single_line.jsonl"
    res = run_fim_single_line(comp, family="qwen", limit=args.limit, samples_path=samples)

    print(json.dumps(res, indent=2))
    for k, v in BASELINES.items():
        print(f"  {k:22s} {v:.1%}")
    print(f"  {comp.name:22s} {res['exact_match']:.1%}")
    print("samples ->", samples)


if __name__ == "__main__":
    main()
