"""Everything a transplant build or eval needs, loaded the same way by every script."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.config import QwenDonorConfig
from sentinal.data.calib import read_calib
from sentinal.io.weights import iter_tensors
from sentinal.transplant.calibrate import CalibStats

DONOR_BPB = {"Qwen2.5-Coder-1.5B": 0.383}  # measured once on the same held-out files


@dataclass
class TransplantInputs:
    dc: QwenDonorConfig
    stats: CalibStats
    kept: list[int]  # new token id -> old donor id
    tok: Tokenizer  # Trimmed tokenizers
    held_out: list[str]  # eval texts  (last 10% of the calibration set)
    sd: dict | None  # donor weights, fp32 (None if load_weights = False)


def load_inputs(
    donor: str,
    vocab_size: int,
    eval_files: int = 30,
    load_weights: bool = True,
    stats_name: str = "calib_stats.pt",
) -> TransplantInputs:
    dc = QwenDonorConfig.from_hf(paths.donor(donor))
    stats = CalibStats.load(paths.TRANSPLANT / donor / stats_name)
    vocab_dir = paths.TRANSPLANT / f"{donor}-vocab{vocab_size}"
    kept = torch.load(vocab_dir / "kept_old_ids.pt").tolist()
    tok = Tokenizer.from_file(str(vocab_dir / "tokenizer.json"))
    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    held_out = texts[int(0.9 * len(texts)) :][:eval_files]
    sd = dict(iter_tensors(paths.donor(donor), dtype=torch.float32)) if load_weights else None
    return TransplantInputs(dc, stats, kept, tok, held_out, sd)
