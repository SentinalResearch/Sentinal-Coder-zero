"""Load a Sentinal checkpoint folder (config.yaml + model.safetensors) onto a device."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from sentinal.config import SentinalConfig, load_yaml
from sentinal.model.sentinal import SentinalModel
from sentinal.sparse.teal import maybe_apply
from sentinal.transplant.share_sim import maybe_share


def load_checkpoint(
    ckpt_dir: str | Path, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16
) -> SentinalModel:
    ckpt = Path(ckpt_dir)
    cfg = load_yaml(SentinalConfig, ckpt / "config.yaml")
    with torch.device("meta"):  # build the structure without allocating
        model = SentinalModel(cfg)
    sd = load_file(str(ckpt / "model.safetensors"), device=device)
    model.load_state_dict(sd, True, assign=True)  # use the loaded tensors directly
    for name, buf in model.named_buffers():
        if buf.is_meta:
            *path, leaf = name.split(".")
            owner = model.get_submodule(".".join(path))
            setattr(owner, leaf, torch.zeros(buf.shape, device=device, dtype=buf.dtype))
    assert not any(p.is_meta for p in model.parameters()), "some weights were not loaded"
    model = model.to(dtype).eval()
    model = maybe_share(
        model, ckpt
    )  # 1. looped-core simulation (edits weights), if SENTINAL_SHARE is set
    return maybe_apply(
        model
    )  # 2. TEAL sparsity (calibrates on final weights), if SENTINAL_SPARSITY is set
