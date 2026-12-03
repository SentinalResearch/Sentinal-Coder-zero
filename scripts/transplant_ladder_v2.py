"""v2 ladder at width 1280: cost of loop sharing (LoRA rank) and of MoE sparsity (top-k).

Run:  python scripts/transplant_ladder_v2.py
Reference points: donor 0.383 | width-1280 dense, all layers (L2c) 0.521 | random 3.925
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
from sentinal.transplant.build import build_v2_from_qwen, init_model
from sentinal.transplant.calibrate import CalibStats

#            name                                    (config overrides,            runtime top-k)
VARIANTS = {
    "V0 full-rank LoRA, top-k 8 (should ≈ 0.52)": (["loop_lora_rank=1280"], None, False),
    "V1 LoRA rank 256": (["loop_lora_rank=256"], None, False),
    "V2 LoRA rank 128": (["loop_lora_rank=128"], None, False),
    "V3 LoRA rank 64": (["loop_lora_rank=64"], None, False),
    "V4 no LoRA (pure weight sharing)": (["loop_lora_rank=0"], None, False),
    "V5 rank 128, top-k 4": (["loop_lora_rank=128"], 4, True),
    "V5b rank 128, top-k 4, no rescale": (["loop_lora_rank=128"], 4, False),
    "V6 rank 128, top-k 2": (["loop_lora_rank=128"], 2, True),
    "V6b rank 128, top-k 2, no rescale": (["loop_lora_rank=128"], 2, False),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--config", default="configs/sentinal_v2_q.yaml")
    ap.add_argument("--eval-files", type=int, default=30)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    dc = QwenDonorConfig.from_hf(paths.donor(args.donor))
    stats = CalibStats.load(paths.TRANSPLANT / args.donor / "calib_stats.pt")
    base = load_yaml(SentinalConfig, args.config)
    vocab_dir = paths.TRANSPLANT / f"{args.donor}-vocab{base.vocab_size}"
    kept = torch.load(vocab_dir / "kept_old_ids.pt").tolist()
    tok = Tokenizer.from_file(str(vocab_dir / "tokenizer.json"))
    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    held_out = texts[int(0.9 * len(texts)) :][: args.eval_files]
    sd = dict(iter_tensors(paths.donor(args.donor), dtype=torch.float32))

    results = {}
    for name, (overrides, top_k, rescale) in VARIANTS.items():
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        tc = load_yaml(SentinalConfig, args.config, overrides)
        new_sd, report = build_v2_from_qwen(sd, dc, stats, kept, tc)
        model = init_model(tc, new_sd).to("cuda:0").eval()
        del new_sd
        if top_k:
            model.set_top_k(top_k, rescale=rescale)
        bpb = bpb_sentinal(model, tok, held_out, n_loops=tc.max_loops)
        results[name] = {
            "bpb": round(bpb, 4),
            "lora_rel_error": report["lora_rel_error_mean"],
            "params_M": round(model.num_params() / 1e6, 1),
        }
        print(
            f"{name:46s} bpb = {bpb:.4f} | LoRA rel. error {report['lora_rel_error_mean']} | "
            f"{results[name]['params_M']}M params",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out = paths.TRANSPLANT / args.donor / "ladder_v2.json"
    out.write_text(json.dumps(results, indent=2))
    print("->", out)


if __name__ == "__main__":
    main()
