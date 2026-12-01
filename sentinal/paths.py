"""Single source of truth for paths.

Code lives in the repo. Data, weights, checkpoints and runs live on the data drive
(SENTINAL_DATA, default /data). Never hard-code a path anywhere else.

Run:  python -m sentinal.paths      # create folders and print the layout
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs"

DATA_ROOT = Path(os.environ.get("SENTINAL_DATA", "/data"))
DONORS = DATA_ROOT / "donors"
RAW = DATA_ROOT / "raw"
SHARDS = DATA_ROOT / "shards"
CALIB = DATA_ROOT / "calib"
CHECKPOINTS = DATA_ROOT / "checkpoints"
RUNS = DATA_ROOT / "runs"
HF_CACHE = DATA_ROOT / "hf_cache"
WANDB_DIR = DATA_ROOT / "wandb"
TRANSPLANT: Path = (
    DATA_ROOT / "transplant"
)  # trimmed tokenizers, calibration stats, transplanted inits

ALL_DIRS = [DONORS, RAW, SHARDS, CALIB, CHECKPOINTS, RUNS, HF_CACHE, WANDB_DIR, TRANSPLANT]


def donor(name: str) -> Path:
    """ "Path of a downloaded donor, e.g. donor('Qwen2.5-Coder-0.5B')."""
    return DONORS / name


def run_dir(name: str) -> Path:
    return RUNS / name


def ensure() -> None:
    """Create the folder layout. Fails loudly if the data drive isn't there."""
    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"{DATA_ROOT} does not exist. Is the data drive mounted? (or set SENTINAL_DATA)"
        )
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024**3


if __name__ == "__main__":
    ensure()
    print(f"repo       {REPO}")
    print(f"data root  {DATA_ROOT}  ({free_gb(DATA_ROOT):.0f} GB free)")
    for d in ALL_DIRS:
        print(f"  {d}")
    hf = os.environ.get(
        "HF_HOME", "(not set: defaults to ~/.cache/huggingface on the system disk!)"
    )
    print(f"HF_HOME    {hf}")
