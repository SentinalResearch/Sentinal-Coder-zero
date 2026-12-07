"""Python calibration set for the transplant: statistics only, never used for training.

Source tonight: .py files from installed packages. After M3: a Stack v2 sample.
Output: JSONL, one {"text", "path"} per file, deduplicated, shuffled with a fixed seed.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE = "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"


def find_python_files(
    roots: list[Path], min_bytes: int = 1_000, max_bytes: int = 100_000
) -> list[Path]:
    files = set()
    for root in roots:
        for p in root.rglob("*.py"):
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if min_bytes <= size <= max_bytes and "/tests/" not in str(p):
                files.add(p.resolve())
    return sorted(files)


def build_calib(
    roots: list[Path], out_path: Path, target_chars: int = 8_000_000, seed: int = 0
) -> dict:
    files = find_python_files(roots)
    random.Random(seed).shuffle(files)
    seen, n_files, n_chars = set(), 0, 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for p in files:
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            digest = hashlib.sha1(text.encode()).hexdigest()
            if digest in seen:  # exact duplicates (vendored copies)
                continue
            seen.add(digest)
            f.write(json.dumps({"text": text, "path": str(p)}) + "\n")
            n_files += 1
            n_chars += len(text)
            if n_chars >= target_chars:
                break
    return {"files": n_files, "chars": n_chars, "candidates": len(files), "out": str(out_path)}


def read_calib(path: Path, limit: int | None = None) -> list[str]:
    texts = []
    with path.open() as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            texts.append(json.loads(line)["text"])
    return texts


def fim_transform(text: str, rng, rate: float = 0.5, max_middle_lines: int = 10) -> str:
    """With probability `rate`, rewrite a file into Qwen's PSM FIM format:
    <|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>middle
    The middle is 1..max_middle_lines whole lines, and half the time it starts mid-line,
    like a cursor inside a line in the editor."""
    lines = text.splitlines(keepends=True)
    if rng.random() >= rate or len(lines) < 4:
        return text
    a = rng.randrange(1, len(lines) - 1)
    b = min(len(lines) - 1, a + rng.randint(1, max_middle_lines))
    pre, mid, suf = "".join(lines[:a]), "".join(lines[a:b]), "".join(lines[b:])
    if rng.random() < 0.5 and len(lines[a]) > 2:
        cut = rng.randrange(1, len(lines[a]) - 1)
        pre, mid = pre + lines[a][:cut], lines[a][cut:] + "".join(lines[a + 1 : b])
    return f"{FIM_PREFIX}{pre}{FIM_SUFFIX}{suf}{FIM_MIDDLE}{mid}"
