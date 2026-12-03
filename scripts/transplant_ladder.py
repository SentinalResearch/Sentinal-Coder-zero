"""Transplant ladder: add one transform at a time to find where the donor's knowledge is lost.

Run:  python scripts/transplant_ladder.py --donor Qwen2.5-Coder-1.5B
Needs the cached calib_stats.pt from transplant_qwen.py.
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.config import QwenDonorConfig, SentinalConfig, load_yaml
from sentinal.data.calib import read_calib
from sentinal.eval.bpb import bpb_sentinal
from sentinal.io.weights import iter_tensors
from sentinal.transplant.build import build_from_qwen, init_model
from sentinal.transplant.calibrate import CalibStats

# Full-size, no compression: 26 dense layers + 1 "core" layer whose single expert is the whole FFN + 1 coda
FULL = ["d_model=1536", "n_kv_heads=2", "head_dim=128", "n_prelude=26", "n_core=1", "n_coda=1",
        "max_loops=1", "dense_ffn_hidden=8960", "n_experts=1", "n_shared_experts=0", "top_k=1",
        "expert_hidden=8960", "tie_embeddings=false"]
SPLIT = ["d_model=768", "n_kv_heads=4", "head_dim=64"]
LADDER = {
    "L0 exact: rotation only, untied":    FULL,
    "L1 + tied embeddings":               FULL + ["tie_embeddings=true"],
    "L2 + width 768":                     FULL + ["d_model=768"],
    "L3 + KV-head split":                 FULL + SPLIT,
    "L4 + dense FFN 2560":                FULL + SPLIT + ["dense_ffn_hidden=2560"],
    "L5 v1 depth + MoE, untied":          ["tie_embeddings=false"],
    "L6 v1 as run (tied)":                [],
    "L2b + width 1024":                   FULL + ["d_model=1024"],
    "L2c + width 1280":                   FULL + ["d_model=1280"],
    "L2d + width 1536":                   FULL + ["d_model=1536"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--config", default="configs/sentinal_v0_q.yaml")
    ap.add_argument("--eval-files", type=int, default=30)
    ap.add_argument("--only", nargs="*", default=None, help="run only steps starting with these, e.g. L0 L1")
    args = ap.parse_args()

    dc = QwenDonorConfig.from_hf(paths.donor(args.donor))
    stats = CalibStats.load(paths.TRANSPLANT / args.donor / "calib_stats.pt")
    base = load_yaml(SentinalConfig, args.config)
    vocab_dir = paths.TRANSPLANT / f"{args.donor}-vocab{base.vocab_size}"
    kept = torch.load(vocab_dir / "kept_old_ids.pt").tolist()
    tok = Tokenizer.from_file(str(vocab_dir / "tokenizer.json"))
    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    held_out = texts[int(0.9 * len(texts)):][: args.eval_files]
    sd = dict(iter_tensors(paths.donor(args.donor), dtype=torch.float32))   # once, on CPU

    results = {}
    for name, overrides in LADDER.items():
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        tc = load_yaml(SentinalConfig, args.config, overrides)
        new_sd, _ = build_from_qwen(sd, dc, stats, kept, tc)
        model = init_model(tc, new_sd).to("cuda:0").eval()
        del new_sd
        results[name] = round(bpb_sentinal(model, tok, held_out, n_loops=tc.max_loops), 4)
        print(f"{name:40s} bpb = {results[name]}", flush=True)
        del model
        torch.cuda.empty_cache()

    out = paths.TRANSPLANT / args.donor / "ladder.json"
    out.write_text(json.dumps(results, indent=2))
    print("->", out, "| donor bpb was 0.3828, random 3.9251")


if __name__ == "__main__":
    main()
