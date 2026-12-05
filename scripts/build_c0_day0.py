"""Build the Sentinal-Coder-0 day-0 checkpoint from Qwen2.5-Coder-1.5B.

attn_per_loop at full width reproduces the donor up to the PCA/vocab-trim step
(expect bpb ~0.52, same as ladder V0). Saves bf16 weights + config + report.

    python scripts/build_c0_day0.py --out c0-day0
"""

import argparse
import json
import subprocess
import time

import torch
from safetensors.torch import save_file

from sentinal import paths
from sentinal.config import SentinalConfig, load_yaml, save_yaml
from sentinal.eval.bpb import bpb_sentinal
from sentinal.transplant.build import build_v2_from_qwen, init_model
from sentinal.transplant.inputs import DONOR_BPB, load_inputs
from sentinal.transplant.width_pca import combined_cov, pca_basis


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--config", default="configs/sentinal_c0.yaml")
    ap.add_argument("--out", default="c0-day0-fim")
    ap.add_argument("--eval-files", type=int, default=30)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. top_k=4")
    ap.add_argument(
        "--stats",
        default="calib_stats_fim.pt",
        help="calibration stats file in /data/transplant/<donor>/",
    )
    args = ap.parse_args()
    t0 = time.time()

    tc = load_yaml(SentinalConfig, args.config, args.set)
    assert tc.attn_per_loop and tc.loop_lora_rank == 0, "day-0 Coder-0 = separate attention"

    print("1/4 loading donor, calibration stats, vocab trim", flush=True)
    inp = load_inputs(args.donor, tc.vocab_size, args.eval_files, stats_name=args.stats)

    print("2/4 build_v2_from_qwen (CPU)", flush=True)
    new_sd, report = build_v2_from_qwen(inp.sd, inp.dc, inp.stats, inp.kept, tc)
    Q, _ = pca_basis(combined_cov(inp.stats), tc.d_model)
    E_trim = inp.sd["model.embed_tokens.weight"].float()[torch.tensor(inp.kept)]
    assert torch.allclose(new_sd["embed_tokens.weight"], E_trim @ Q, atol=1e-4), "Q mismatch"
    del E_trim
    inp.sd = None  # free the donor (6 GB)
    model = init_model(tc, new_sd).eval()
    del new_sd  # free the built dict (5 GB)

    n_params = model.num_params(exclude_extras=True)
    n_extras = sum(p.numel() for p in model.parameters()) - n_params
    expected = tc.param_counts()["total"]
    assert n_params == expected, f"model has {n_params:,} params, config says {expected:,}"
    print(f"   {n_params:,} params (+ {n_extras:,} training extras: MTP head, exit gate)")

    print("3/4 day-0 bpb (GPU, fp32 like the ladder)", flush=True)
    model = model.to("cuda:0")
    bpb = bpb_sentinal(model, inp.tok, inp.held_out, n_loops=tc.max_loops)
    donor_bpb = DONOR_BPB.get(args.donor)
    print(f"   donor {donor_bpb} | Coder-0 day 0 {bpb:.4f} | ladder V0 0.5214", flush=True)

    print("4/4 saving bf16", flush=True)
    ckpt = paths.CHECKPOINTS / args.out
    ckpt.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in model.state_dict().items()
    }
    save_file(state, str(ckpt / "model.safetensors"), metadata={"format": "pt"})
    torch.save(Q.contiguous(), ckpt / "Q.pt")  # (1536, 1280), fp32
    save_yaml(tc, ckpt / "config.yaml")
    (ckpt / "report.json").write_text(
        json.dumps(
            {
                "model": "Sentinal-Coder-0 day 0",
                "donor": args.donor,
                "git_commit": git_commit(),
                "minutes": round((time.time() - t0) / 60, 1),
                "params": {**tc.param_counts(), "training_extras": n_extras},
                "bpb": {"donor": donor_bpb, "day0": round(bpb, 4), "eval_files": args.eval_files},
                "calib_stats": args.stats,
                "build": report,
            },
            indent=2,
        )
    )
    print(f"   saved {ckpt} ({n_params / 1e9:.3f}B params)", flush=True)


if __name__ == "__main__":
    main()
