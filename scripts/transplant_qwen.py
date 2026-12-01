"""Transplant Qwen2.5-Coder into Sentinal (v1) and measure day 0: donor vs transplant vs random.

Run:  python scripts/transplant_qwen.py --donor Qwen2.5-Coder-1.5B --config configs/sentinal_v0_q.yaml
Calibration stats are cached; delete calib_stats.pt to recompute.
"""

import argparse
import json
import shutil

import torch
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.config import QwenDonorConfig, SentinalConfig, load_yaml, save_yaml
from sentinal.data.calib import read_calib
from sentinal.donors import load_donor
from sentinal.eval.bpb import bpb_hf, bpb_sentinal
from sentinal.io.weights import iter_tensors
from sentinal.model.sentinal import SentinalModel
from sentinal.transplant.build import build_from_qwen, init_model
from sentinal.transplant.calibrate import CalibStats, collect, make_chunks
from sentinal.utils.tracking import Tracker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--config", default="configs/sentinal_v0_q.yaml")
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--eval-files", type=int, default=50)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    tc = load_yaml(SentinalConfig, args.config)
    dc = QwenDonorConfig.from_hf(paths.donor(args.donor))
    name = args.name or f"transplant-{args.donor}-v1"
    vocab_dir = paths.TRANSPLANT / f"{args.donor}-vocab{tc.vocab_size}"
    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    split = int(0.9 * len(texts))  # same split as trim_vocab.py
    fit, held_out = texts[:split], texts[split:][: args.eval_files]
    tracker = Tracker(
        name,
        config={"donor": args.donor, **vars(tc)},
        mode="disabled" if args.no_wandb else "online",
        group="transplant",
    )

    # 1) calibration stats (donor space) + donor's own day-0 score
    donor, tok = load_donor(args.donor, device="cuda:0")
    stats_path = paths.TRANSPLANT / args.donor / "calib_stats.pt"
    if stats_path.exists():
        stats = CalibStats.load(stats_path)
    else:
        stats = collect(donor, make_chunks(tok, fit, max_seqs=args.max_seqs))
        stats.save(stats_path)
    results = {"donor_bpb": bpb_hf(donor, tok, held_out)}
    del donor
    torch.cuda.empty_cache()

    # 2) build the transplant on CPU
    sd = dict(iter_tensors(paths.donor(args.donor), dtype=torch.float32))
    kept = torch.load(vocab_dir / "kept_old_ids.pt").tolist()
    new_sd, report = build_from_qwen(sd, dc, stats, kept, tc)
    del sd
    model = init_model(tc, new_sd).to("cuda:0").eval()
    new_tok = Tokenizer.from_file(str(vocab_dir / "tokenizer.json"))

    # 3) day-0 scores
    results["transplant_bpb_loops1"] = bpb_sentinal(model, new_tok, held_out, n_loops=1)
    results["transplant_bpb_loops2"] = bpb_sentinal(model, new_tok, held_out, n_loops=2)
    out_dir = paths.CHECKPOINTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "init.pt")
    save_yaml(tc, out_dir / "config.yaml")
    shutil.copy(vocab_dir / "tokenizer.json", out_dir / "tokenizer.json")
    del model
    torch.cuda.empty_cache()

    torch.manual_seed(0)
    random_model = SentinalModel(tc).to("cuda:0").eval()
    results["random_bpb"] = bpb_sentinal(random_model, new_tok, held_out, n_loops=2)

    results = {k: round(v, 4) for k, v in results.items()}
    (out_dir / "day0_report.json").write_text(json.dumps({**results, **report}, indent=2))
    tracker.summary(results)
    tracker.finish()
    print(json.dumps(results, indent=2))
    print(f"PCA energy kept: {report['pca_energy_retained']:.1%} | plan: {report['plan']}")
    print("->", out_dir)


if __name__ == "__main__":
    main()
