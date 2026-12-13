"""Save a copy of a checkpoint at a smaller top-k (rescale=False baked into the experts).

python scripts/bake_k.py --src c0w-day0 --k 4 --out c0w-day0-k4
"""

import argparse
import json
import shutil

import torch
from safetensors.torch import load_file, save_file

from sentinal import paths
from sentinal.config import SentinalConfig, load_yaml, save_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src, out = paths.CHECKPOINTS / args.src, paths.CHECKPOINTS / args.out
    cfg = load_yaml(SentinalConfig, src / "config.yaml")
    sd = load_file(str(src / "model.safetensors"))
    scale = args.k / cfg.top_k
    for n in sd:
        if n.endswith("moe.experts.down"):
            sd[n] = (sd[n].float() * scale).to(torch.bfloat16)
    cfg.top_k = args.k
    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    save_yaml(cfg, out / "config.yaml")
    if (src / "Q.pt").exists():  # optional
        shutil.copy(src / "Q.pt", out / "Q.pt")
    (out / "report.json").write_text(json.dumps({"from": args.src, "top_k": args.k}, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
