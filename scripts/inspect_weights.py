"""Print a checkpoint's structure: tensor patterns, shapes, dtypes, parameter count.

Run:  python scripts/inspect_weights.py /data/donors/Qwen2.5-Coder-0.5B
      python scripts/inspect_weights.py <dir> --full     # every tensor
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from sentinal.io.weights import tensor_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    d = Path(args.model_dir)

    meta = tensor_meta(d)
    total = sum(math.prod(shape) for shape, _ in meta.values())

    # model.layers.17.mlp.up_proj.weight -> model.layers.{i}.mlp.up_proj.weight
    groups: dict[str, list] = defaultdict(list)
    for name, (shape, dtype) in meta.items():
        groups[re.sub(r"\.\d+\.", ".{i}.", name)].append((shape, dtype))

    print(f"{len(meta)} tensors, {total / 1e6:.1f}M parameters (elements)\n")
    for pattern in sorted(groups):
        items = groups[pattern]
        shapes = {s for s, _ in items}
        dtypes = {t for _, t in items}
        shape_str = (
            str(next(iter(shapes))) if len(shapes) == 1 else f"{len(shapes)} different shapes"
        )
        print(f"{len(items):4d} x  {pattern:60s} {shape_str:22s} {','.join(sorted(dtypes))}")

    print("\ntied embeddings:", "lm_head.weight" not in meta)

    cfg = d / "config.json"
    if cfg.exists():
        raw = json.loads(cfg.read_text())
        keys = [
            "model_type",
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "rope_theta",
            "rms_norm_eps",
            "tie_word_embeddings",
            "max_position_embeddings",
        ]
        print("\nconfig:", {k: raw[k] for k in keys if k in raw})

    if args.full:
        print()
        for name, (shape, dtype) in sorted(meta.items()):
            print(f"{name:70s} {shape!s:22s} {dtype}")


if __name__ == "__main__":
    main()
