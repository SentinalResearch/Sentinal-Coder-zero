"""Build the Python calibration set.

Run:  python scripts/build_calib.py                                  # from installed packages
      python scripts/build_calib.py --roots /some/python/code --chars 8000000
"""

import argparse
import sys
from pathlib import Path

from sentinal import paths
from sentinal.data.calib import build_calib


def main() -> None:
    default_root = Path(sys.prefix) / "lib"  # the venv's site-packages
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", type=Path, default=[default_root])
    ap.add_argument("--chars", type=int, default=8_000_000)  # ~2.5M tokens
    ap.add_argument("--out", type=Path, default=paths.CALIB / "python_calib_v0.jsonl")
    args = ap.parse_args()
    paths.ensure()
    print(build_calib(args.roots, args.out, target_chars=args.chars))


if __name__ == "__main__":
    main()
