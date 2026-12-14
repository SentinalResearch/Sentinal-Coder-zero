"""HumanEval single-line FIM exact match for a Sentinal checkpoint, through the CUDA-graph engine.

Same prompts and scoring as scripts/eval_fim_c0.py (sentinal.eval.fim), but it runs on GraphEngine and
can set the number of experts, so it works for unbaked checkpoints (config top_k 8) at k < 8:

  python scripts/eval_fim_engine.py --ckpt /data/checkpoints/r1p-k4/final --top-k 4
  python scripts/eval_fim_engine.py --ckpt /data/checkpoints/c0w-rebuilt --top-k 8 --name rebuilt_k8
  python scripts/eval_fim_engine.py --ckpt NEW --top-k 4 --baseline /data/runs/eval_fim_engine/OLD.json

--top-k: experts per token, kept experts keep their weight (set_top_k(k, rescale=False)). It is applied
only when the checkpoint's config says top_k 8 and k < 8; checkpoints saved by train_recover.py or
bake_k.py already have k baked in and are run as they are. ~1-3 minutes per model.
Writes <out-dir>/<name>.json ({task_id: hit}) and prints exact match; --baseline adds a paired
McNemar test against an earlier run. Compare engine runs with engine runs only.
"""

import argparse
import json
import time
from math import comb
from pathlib import Path

import torch
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.donors import fim_prompt
from sentinal.engine.graph import GraphEngine
from sentinal.engine.load import load_checkpoint
from sentinal.engine.sampling import STOP_TOKENS, GenConfig, generate, special_ids


def first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    tasks = sorted(set(a) & set(b))
    fixed = sum(1 for t in tasks if not a[t] and b[t])
    broke = sum(1 for t in tasks if a[t] and not b[t])
    n, k = fixed + broke, min(fixed, broke)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return fixed, broke, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--top-k", type=int, default=None, help="experts per token (default: as the checkpoint)")
    ap.add_argument("--name", default=None, help="result name (default: checkpoint folder + _k<k>)")
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--vocab-size", type=int, default=49152)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=str(paths.RUNS / "eval_fim_engine"))
    ap.add_argument("--baseline", default=None, help="an earlier <name>.json to compare with (paired McNemar)")
    args = ap.parse_args()

    from human_eval_infilling.data import read_problems

    torch.cuda.set_device(args.device)  # Triton kernels and CUDA graphs use the current device
    tok = Tokenizer.from_file(str(paths.TRANSPLANT / f"{args.donor}-vocab{args.vocab_size}" / "tokenizer.json"))
    # the metric reads the first line only, so stop at the first token containing a newline
    stops = set(special_ids(tok, STOP_TOKENS)) | {
        i for i in range(tok.get_vocab_size()) if "\n" in tok.decode([i])
    }
    problems = read_problems(benchmark_name="single-line")
    task_ids = sorted(problems)[: args.limit] if args.limit else sorted(problems)

    t0 = time.time()
    model = load_checkpoint(args.ckpt, args.device)
    k = args.top_k or model.cfg.top_k
    if model.cfg.top_k == 8 and k < 8:
        model.set_top_k(k, rescale=False)
    elif args.top_k and args.top_k != model.cfg.top_k:
        raise SystemExit(f"{args.ckpt} has k={model.cfg.top_k} baked in; --top-k {args.top_k} does not apply")
    eng = GraphEngine(model, max_len=args.max_len, triton_moe=True)
    warm = torch.randint(0, model.cfg.vocab_size, (1, 8), device=args.device)
    eng.reset()
    eng.forward(warm)
    eng.forward(warm[:, :1])  # the first one-token step records the CUDA graph
    eng.reset()

    gc = GenConfig(max_new_tokens=args.max_new, stop_ids=stops)
    hits = {}
    with torch.inference_mode():
        for t in task_ids:
            p = fim_prompt(problems[t]["prompt"], problems[t]["suffix"], "qwen")
            out = generate(eng, tok.encode(p).ids, gc)
            text = tok.decode(out["tokens"], skip_special_tokens=True)
            hits[t] = first_line(text) == first_line(problems[t]["canonical_solution"])

    name = args.name or f"{Path(args.ckpt).parent.name if Path(args.ckpt).name == 'final' else Path(args.ckpt).name}_k{k}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(hits))
    print(f"{name}: k={k}  FIM single-line EM {sum(hits.values()) / len(hits):.1%}  "
          f"(n={len(hits)}, {time.time() - t0:.0f}s) -> {out_dir / (name + '.json')}")
    if args.baseline:
        fixed, broke, p = mcnemar(json.loads(Path(args.baseline).read_text()), hits)
        print(f"  vs {args.baseline}: fixed {fixed}, broke {broke}, exact McNemar p = {p:.2g}")


if __name__ == "__main__":
    main()
