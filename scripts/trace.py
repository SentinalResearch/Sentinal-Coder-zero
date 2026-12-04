"""Trace a prompt (or a FIM case) through Coder-0 and summarize what happened inside.

python scripts/trace.py --prompt 'def fibonacci(n):\n'
python scripts/trace.py --fim-prefix 'def mean(xs):\n    ' --fim-suffix '\n    return total / len(xs)\n'
"""

import argparse
import codecs
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

from sentinal import paths
from sentinal.engine.load import load_checkpoint
from sentinal.engine.sampling import STOP_TOKENS, GenConfig, fim_prompt, special_ids
from sentinal.engine.trace import TraceEngine, generate_traced


def settle_pass(passes) -> str:
    """First pass from which the chosen token stays the logit-lens top-1 until the end."""
    name = passes[-1]["name"]
    for e in reversed(passes):
        if e["lens"]["rank_chosen"] != 0:
            break
        name = e["name"]
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--fim-prefix", default=None)
    ap.add_argument("--fim-suffix", default="")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--watch", nargs="*", default=["<|endoftext|>"])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    unescape = lambda s: codecs.decode(s, "unicode_escape")  # lets you type \n on the command line

    model = load_checkpoint(args.ckpt)
    tok = Tokenizer.from_file(
        str(paths.TRANSPLANT / f"{args.donor}-vocab{model.cfg.vocab_size}" / "tokenizer.json")
    )
    watch = {w: tok.token_to_id(w) for w in args.watch if tok.token_to_id(w) is not None}
    eng = TraceEngine(model, max_len=4096, tok=tok, watch=watch)

    if args.fim_prefix is not None:
        prefix, suffix = unescape(args.fim_prefix), unescape(args.fim_suffix)
        ids, kind = fim_prompt(tok, prefix, suffix), "fim"
    else:
        ids, kind = tok.encode(unescape(args.prompt)).ids, "prompt"

    name = args.name or f"{Path(args.ckpt).name}-{kind}-{time.strftime('%H%M%S')}"
    out = paths.RUNS / "traces" / f"{name}.jsonl"
    gc = GenConfig(max_new_tokens=args.max_new, stop_ids=set(special_ids(tok, STOP_TOKENS)))
    generate_traced(eng, ids, gc, out, meta={"ckpt": args.ckpt, "kind": kind})

    steps = [json.loads(l) for l in out.open()][1:]
    wcols = "".join(f" {w[:12]:>12s}" for w in watch)
    print(
        f"\n{'step':>4} {'token':16s} {'p':>5} {'settles at':>12} {'home':>5} {'Δloop':>6}{wcols}"
    )
    for s in steps:
        core = [e for e in s["passes"] if "moe" in e]
        home = sum(e["moe"]["home_frac"] for e in core) / len(core)
        chg = [
            e["moe"]["change_vs_prev_loop"]
            for e in core
            if e["moe"]["change_vs_prev_loop"] is not None
        ]
        wv = "".join(f" {s['final']['watch'][w]:>12d}" for w in watch)
        print(
            f"{s['step']:>4} {s['token']!r:16s} {s['final']['top'][0]['p']:>5.2f} "
            f"{settle_pass(s['passes']):>12} {home:>5.2f} {sum(chg) / len(chg):>6.2f}{wv}"
        )
    print("\ntrace ->", out)


if __name__ == "__main__":
    main()
