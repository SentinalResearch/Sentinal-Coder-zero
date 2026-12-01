"""FIM smoke test: the donor fills in the middle of 5 Python snippets.

Run:  python scripts/fim_smoke.py [--donor Qwen2.5-Coder-1.5B]
"""

import argparse
import time

import torch

from sentinal.donors import fim_prompt, load_donor, stop_ids

CASES = [
    ("def add(a: int, b: int) -> int:\n    ", "\n\nprint(add(2, 3))\n"),
    ("import json\n\ndef load(path):\n    with open(path) as f:\n        ", "\n"),
    ("def is_even(n):\n    return ", "\n"),
    (
        "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        ",
        "\n\n    def pop(self):\n        return self.items.pop()\n",
    ),
    ("nums = [3, 1, 2]\nsorted_nums = ", "\nprint(sorted_nums)\n"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-0.5B")
    args = ap.parse_args()

    model, tok = load_donor(args.donor)
    stops = stop_ids(tok)
    for prefix, suffix in CASES:
        ids = tok(fim_prompt(prefix, suffix), return_tensors="pt").input_ids.to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                ids, max_new_tokens=64, do_sample=False, eos_token_id=stops, pad_token_id=stops[0]
            )
        new = out[0, ids.shape[1] :]
        dt = time.perf_counter() - t0
        middle = tok.decode(new, skip_special_tokens=True)
        print(
            f"--- {len(new)} tokens, {len(new) / dt:.0f} tok/s\n"
            f"{prefix}\033[92m{middle}\033[0m{suffix}"
        )


if __name__ == "__main__":
    main()
