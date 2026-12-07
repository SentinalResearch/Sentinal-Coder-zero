"""Add a zero-initialised planner + drafter to a checkpoint and prove the model is unchanged."""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from sentinal.engine.load import load_checkpoint
from sentinal.model.sentinal import SentinalModel


def chunk(args, c, T, device):
    """Corpus chunk c and its cached donor branches, as tensors of shape (1, T[, K])."""
    meta = json.loads((Path(args.branches) / "meta.json").read_text())
    shape = (meta["n_chunks"], T, meta["k"])
    br = {}
    for name, dt in (
        ("cand", np.int32),
        ("cand_lp", np.float16),
        ("next", np.int32),
        ("next_lp", np.float16),
    ):
        a = np.memmap(Path(args.branches) / f"{name}.bin", dtype=dt, mode="r", shape=shape)[c]
        t = torch.from_numpy(np.asarray(a).copy()).to(device)[None]
        br[name] = t.long() if dt == np.int32 else t.float()
    for dt in (np.uint32, np.uint16):
        data = np.memmap(args.corpus, dtype=dt, mode="r")
        x = np.asarray(data[c * T : (c + 1) * T]).astype(np.int64)
        if x.max() < 49152:
            return torch.from_numpy(x).to(device)[None], br
    raise ValueError("corpus dtype")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--dst", default="/data/checkpoints/c0w-plan-day0")
    ap.add_argument("--mode", default="branches", choices=["branches", "adapter"])
    ap.add_argument("--branches", default="/data/phase2/branches_v0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    args = ap.parse_args()
    dev = "cuda:0"

    src = load_checkpoint(args.src, dev).eval()
    cfg = dataclasses.replace(src.cfg, plan=True, plan_mode=args.mode)
    torch.manual_seed(0)
    with torch.device(dev):
        new = SentinalModel(cfg)
    missing, unexpected = new.load_state_dict(src.state_dict(), strict=False)
    assert not unexpected, unexpected[:5]
    assert all(k.startswith(("planner.", "drafter.")) for k in missing), missing[:5]
    new = new.to(torch.bfloat16).eval()
    print(
        f"added {sum(p.numel() for n, p in new.named_parameters() if n.startswith('planner.')) / 1e6:.1f}M "
        f"planner + {sum(p.numel() for n, p in new.named_parameters() if n.startswith('drafter.')) / 1e6:.1f}M "
        f"drafter params ({args.mode})"
    )

    x, br = chunk(args, 0, 1024, dev)
    with torch.no_grad():
        a = src(x)["logits"]
        b = new(x, plan=br)["logits"]
        c = new(x)["logits"]
    print(f"plan path on vs c0w-day0: max |diff| {(a - b).abs().max().item()}   (must be 0.0)")
    print(f"plan path off vs c0w-day0: max |diff| {(a - c).abs().max().item()}  (must be 0.0)")

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in new.state_dict().items()}, str(dst / "model.safetensors")
    )
    text = (Path(args.src) / "config.yaml").read_text().rstrip("\n")
    (dst / "config.yaml").write_text(
        text + f"\nplan: true\nplan_k: {cfg.plan_k}\nplan_mode: {args.mode}\n"
    )

    del new
    again = load_checkpoint(dst, dev).eval()
    with torch.no_grad():
        d = again(x, plan=br)["logits"]
    print(f"reloaded {dst.name}: max |diff| {(a - d).abs().max().item()}  (must be 0.0)")


if __name__ == "__main__":
    main()
