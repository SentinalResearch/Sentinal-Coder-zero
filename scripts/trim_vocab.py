"""Trim the donor tokenizer to the tokens Python uses, and save it with the kept-id map.

Run:  python scripts/trim_vocab.py --donor Qwen2.5-Coder-1.5B --size 49152
"""

import argparse
import json

from tokenizers import Tokenizer

from sentinal import paths
from sentinal.data.calib import read_calib
from sentinal.transplant.vocab_trim import count_tokens, plan_trim, save_trim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--size", type=int, default=49_152)
    ap.add_argument("--calib", default=str(paths.CALIB / "python_calib_v0.jsonl"))
    args = ap.parse_args()

    tok_path = paths.donor(args.donor) / "tokenizer.json"
    old_tok = Tokenizer.from_file(str(tok_path))
    texts = read_calib(paths.Path(args.calib))
    fit, held_out = texts[: int(0.9 * len(texts))], texts[int(0.9 * len(texts)) :]

    counts = count_tokens(old_tok, fit)
    new_json, kept = plan_trim(json.loads(tok_path.read_text()), counts, args.size)
    new_tok = Tokenizer.from_str(json.dumps(new_json))

    old_n = sum(len(e.ids) for e in old_tok.encode_batch(held_out, add_special_tokens=False))
    new_n = sum(len(e.ids) for e in new_tok.encode_batch(held_out, add_special_tokens=False))
    report = {
        "donor": args.donor,
        "size": len(kept),
        "calib_files": len(texts),
        "held_out_tokens_old": old_n,
        "held_out_tokens_new": new_n,
        "token_increase": round(new_n / old_n - 1, 4),
    }
    out = paths.TRANSPLANT / f"{args.donor}-vocab{args.size}"
    save_trim(out, new_json, kept, report)
    print(json.dumps(report, indent=2), "\n->", out)


if __name__ == "__main__":
    main()
