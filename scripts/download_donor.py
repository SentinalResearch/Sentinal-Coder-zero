"""Download a donor checkpoint and record the exact commit it came from.

Run:  python scripts/download_donor.py Qwen/Qwen2.5-Coder-0.5B
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

PATTERNS = [
    "*.json",
    "*.safetensors",
    "tokenizer*",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "LICENSE*",
    "README*",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", help="e.g. Qwen/Qwen2.5-Coder-0.5B")
    ap.add_argument("--root", default="/data/donors")
    ap.add_argument("--revision", default=None, help="branch, tag or commit (default: main)")
    args = ap.parse_args()

    sha = HfApi().model_info(args.repo, revision=args.revision).sha  # pin the exact commit
    out = Path(args.root) / args.repo.split("/")[-1]
    snapshot_download(args.repo, revision=sha, local_dir=out, allow_patterns=PATTERNS)
    (out / "SOURCE.txt").write_text(f"{args.repo}@{sha}\n")
    print(f"{args.repo}@{sha} -> {out}")


if __name__ == "__main__":
    main()
