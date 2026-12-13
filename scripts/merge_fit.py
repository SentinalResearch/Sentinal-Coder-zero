"""Merge fitted units from several rounds into one checkpoint, baked to the final top-k.

python scripts/merge_fit.py --runs r1 r2 r3 r4 r5 --out c0-fit-k2
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from sentinal import paths
from sentinal.config import SentinalConfig, load_yaml, save_yaml


def first_last_val(run_dir: Path) -> tuple[dict, dict]:
    vals = [json.loads(l)["val"] for l in (run_dir / "log.jsonl").open() if '"val"' in l]
    return vals[0], vals[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--base", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--out", default="c0-fit-k2")
    ap.add_argument("--final-k", type=int, default=2)
    args = ap.parse_args()

    base = Path(args.base)
    cfg = load_yaml(SentinalConfig, base / "config.yaml")
    sd = load_file(str(base / "model.safetensors"))

    replaced, units, before, after = 0, [], {}, {}
    for run in args.runs:
        rd = paths.DATA_ROOT / "fit" / run
        part = load_file(str(rd / "units.safetensors"))
        for k, v in part.items():
            assert k in sd and sd[k].shape == v.shape, f"{run}: unexpected key/shape {k}"
            sd[k] = v
        replaced += len(part)
        units += json.loads((rd / "report.json").read_text())["units"]
        b, a = first_last_val(rd)
        before.update(b)
        after.update(a)

    want = (
        [f"prelude{i}" for i in range(cfg.n_prelude)]
        + [f"core{j}" for j in range(cfg.n_core)]
        + [f"coda{i}" for i in range(cfg.n_coda)]
    )
    missing = [u for u in want if u not in units]
    print(
        f"merged {replaced} tensors from {len(args.runs)} rounds; units missing: {missing or 'none'}"
    )

    # bake rescale=False at the final k into the experts, so the checkpoint is a native k model
    scale = args.final_k / cfg.top_k
    for k in sd:
        if k.endswith("moe.experts.down"):
            sd[k] = (sd[k].float() * scale).to(torch.bfloat16)
    cfg.top_k = args.final_k

    out = paths.CHECKPOINTS / args.out
    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    save_yaml(cfg, out / "config.yaml")
    if (base / "Q.pt").exists():  # optional
        shutil.copy(base / "Q.pt", out / "Q.pt")

    print(f"\n{'pass':>4}  {'start (k=8)':>11}  {'end (k=2)':>9}")
    for p in sorted(after, key=int):
        print(f"{int(p):>4}  {before[p]:>11.4f}  {after[p]:>9.4f}")
    (out / "report.json").write_text(
        json.dumps(
            {
                "model": f"Sentinal-Coder-0 fitted, top-k {args.final_k}",
                "base": str(base),
                "runs": args.runs,
                "units": units,
                "missing": missing,
                "val_rel_error_start": before,
                "val_rel_error_end": after,
            },
            indent=2,
        )
    )
    print("->", out)


if __name__ == "__main__":
    main()
