"""Held-out bpb for checkpoints (fp32, same files and code as the ladder).

python scripts/eval_bpb.py
"""

import argparse
import gc

import torch
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.engine.load import load_checkpoint
from sentinal.eval.bpb import bpb_sentinal
from sentinal.transplant.inputs import DONOR_BPB, load_inputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--eval-files", type=int, default=30)
    ap.add_argument(
        "--ckpts", nargs="*", default=None, help="checkpoint folders, evaluated at their own k"
    )
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(paths.TRANSPLANT / f"{args.donor}-vocab49152" / "tokenizer.json"))
    held_out = load_inputs(args.donor, 49152, args.eval_files, load_weights=False).held_out
    runs = [  # name, checkpoint, runtime top-k (None = as saved)
        ("day 0, k=8", "c0-day0-fim", None),
        ("day 0, k=2 (no fitting)", "c0-day0-fim", 2),
        ("fitted, k=2", "c0-fit-k2", None),
        ("day 0, k=4 (no fitting)", "c0-day0-fim", 4),
        ("fitted, k=4", "c0-fit-k4", None),
    ]
    runs += [(ck, ck, None) for ck in (args.ckpts or [])]
    print(f"  {'donor Qwen2.5-Coder-1.5B':28s} {DONOR_BPB[args.donor]:.4f}")
    for name, ck, k in runs:
        model = load_checkpoint(paths.CHECKPOINTS / ck, "cuda:0", dtype=torch.float32)
        if k is not None:
            model.set_top_k(k, rescale=False)
        bpb = bpb_sentinal(model, tok, held_out, n_loops=model.cfg.max_loops)
        print(f"  {name:28s} {bpb:.4f}")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
