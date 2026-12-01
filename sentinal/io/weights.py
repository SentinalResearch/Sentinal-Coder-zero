"""Lazy, memory-mapped access to safetensors checkpoints.

Never loads a whole checkpoint at once: tensors are read one by one from disk.
Works for single-file and sharded checkpoints (model.safetensors.index.json).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
from safetensors import safe_open


def weight_files(model_dir: str | Path) -> list[Path]:
    """All .safetensors files of a checkpoint, using the shard index when present."""
    d = Path(model_dir)
    index = d / "model.safetensors.index.json"

    if index.exists():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        return [d / s for s in shards]

    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {d}")
    return files


def tensor_meta(model_dir: str | Path) -> dict[str, tuple[tuple[int, ...], str]]:
    """name -> (shape, dtype string) without reading any tensor data."""
    meta: dict[str, tuple[tuple[int, ...], str]] = {}
    for f in weight_files(model_dir):
        with safe_open(f, "pt") as sf:
            for name in sf.keys():
                if name in meta:
                    raise ValueError(f"tensor {name} appears in more than one shard")
                sl = sf.get_slice(name)  # header only, no data read
                meta[name] = (tuple(sl.get_shape()), sl.get_dtype())
    return meta


def iter_tensors(
    model_dir: str | Path,
    names: Iterable[str] | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (name, tensor) one at a time. Optionally filter names and cast floats."""
    wanted = set(names) if names is not None else None
    for f in weight_files(model_dir):
        with safe_open(f, framework="pt", device=str(device)) as sf:
            for name in sf.keys():
                if wanted is not None and name not in wanted:
                    continue
                t = sf.get_tensor(name)
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype)
                yield name, t
