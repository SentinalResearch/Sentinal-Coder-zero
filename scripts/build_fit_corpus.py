"""Token stream for layer-by-layer fitting: Python files from installed packages, 50% in FIM format.

Tokenized with the DONOR's tokenizer: fitting only needs Qwen's hidden states, never our vocab.
Excludes the held-out calibration files (our bpb eval) and benchmark packages (HumanEval/EvalPlus).

    python scripts/build_fit_corpus.py --out /data/fit/corpus_v0
"""

import argparse
import hashlib
import json
import random
import sysconfig
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.data.calib import fim_transform, read_calib

SPECIALS = (
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|fim_pad|>",
    "<|file_sep|>",
    "<|repo_name|>",
    "<|im_start|>",
    "<|im_end|>",
)
SKIP_PARTS = ("human_eval", "humaneval", "evalplus", "/tests/", "/test/")  # benchmarks + test data


def digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--out", default=str(paths.DATA_ROOT / "fit" / "corpus_v0"))
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--min-bytes", type=int, default=1_000)
    ap.add_argument("--max-bytes", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", choices=("donor", "student"), default="donor")
    args = ap.parse_args()

    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    held_out = {digest(t) for t in texts[int(0.9 * len(texts)) :]}  # never train on these

    root = Path(sysconfig.get_paths()["purelib"])  # .venv site-packages
    files = sorted(
        p for p in root.rglob("*.py") if not any(s in str(p).lower() for s in SKIP_PARTS)
    )
    if args.tokenizer == "student":
        tok_path = paths.TRANSPLANT / f"{args.donor}-vocab49152" / "tokenizer.json"
    else:
        tok_path = paths.donor(args.donor) / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    eot = tok.token_to_id("<|endoftext|>")
    rng = random.Random(args.seed)
    rng.shuffle(files)

    seen, ids, n_files, n_fim = set(), [], 0, 0
    for p in files:
        try:
            raw = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if not (args.min_bytes <= len(raw) <= args.max_bytes):
            continue
        for s in SPECIALS:  # literal special-token
            raw = raw.replace(s, "")  # strings in files
        h = digest(raw)
        if h in seen or h in held_out:  # exact duplicates / eval
            continue
        seen.add(h)
        text = fim_transform(raw, rng, args.fim_rate)
        n_fim += text.startswith("<|fim_prefix|>")
        ids.extend(tok.encode(text).ids)
        ids.append(eot)  # file boundary
        n_files += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(ids, dtype=np.uint32)
    arr.tofile(out.with_suffix(".bin"))
    meta = {
        "donor": args.donor,
        "files": n_files,
        "fim_files": n_fim,
        "tokens": int(arr.size),
        "fim_rate": args.fim_rate,
        "source": str(root),
        "held_out_excluded": len(held_out),
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
