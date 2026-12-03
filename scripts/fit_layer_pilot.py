"""Layer-fitting pilot: can ONE shared core layer (+ per-loop LoRA) reproduce TWO donor layers?

Loop 0 must reproduce donor layer la = 2+j, loop 1 donor layer lb = 14+j.
Error is measured on the layer's UPDATE (output - input), since the residual stream itself
would make any error look tiny.
Run:  python scripts/fit_layer_pilot.py --j 0 --rank 128
"""

import argparse
import math

import torch

from sentinal import paths
from sentinal.config import QwenDonorConfig, SentinalConfig, load_yaml
from sentinal.data.calib import read_calib
from sentinal.donors import load_donor
from sentinal.io.weights import iter_tensors
from sentinal.model.layers import RotaryEmbedding
from sentinal.model.loop import CoreLayer
from sentinal.transplant.build import build_v2_from_qwen
from sentinal.transplant.calibrate import CalibStats, make_chunks
from sentinal.transplant.width_pca import combined_cov, pca_basis


@torch.inference_mode()
def capture(donor, chunks: torch.Tensor, layers: list[int]) -> dict:
    """Residual entering / leaving each donor layer, via the public output_hidden_states API."""
    xs, ys = {l: [] for l in layers}, {l: [] for l in layers}
    for i in range(len(chunks)):
        hs = donor(chunks[i : i + 1].to(donor.device), output_hidden_states=True).hidden_states
        for l in layers:
            xs[l].append(hs[l].float().cpu())
            ys[l].append(hs[l + 1].float().cpu())
    return {l: (torch.cat(xs[l]), torch.cat(ys[l])) for l in layers}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--config", default="configs/sentinal_v2_q.yaml")
    ap.add_argument("--j", type=int, default=0)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=512)
    args = ap.parse_args()

    tc = load_yaml(SentinalConfig, args.config, [f"loop_lora_rank={args.rank}"])
    dc = QwenDonorConfig.from_hf(paths.donor(args.donor))
    la, lb = tc.n_prelude + args.j, tc.n_prelude + tc.n_core + args.j

    # 1) donor activations for both layers (cuda:0)
    texts = read_calib(paths.CALIB / "python_calib_v0.jsonl")
    donor, tok = load_donor(args.donor, device="cuda:0")
    acts = capture(
        donor, make_chunks(tok, texts[: int(0.9 * len(texts))], args.seq_len, args.seqs), [la, lb]
    )
    del donor
    torch.cuda.empty_cache()

    # 2) the transplanted core layer j, as a standalone module (cuda:1)
    stats = CalibStats.load(paths.TRANSPLANT / args.donor / "calib_stats.pt")
    Q, _ = pca_basis(combined_cov(stats), tc.d_model)
    kept = torch.load(
        paths.TRANSPLANT / f"{args.donor}-vocab{tc.vocab_size}" / "kept_old_ids.pt"
    ).tolist()
    sd = dict(iter_tensors(paths.donor(args.donor), dtype=torch.float32))
    full, _ = build_v2_from_qwen(sd, dc, stats, kept, tc)
    del sd
    prefix = f"core.layers.{args.j}."
    layer = CoreLayer(tc, is_global=(args.j + 1) % tc.global_every == 0)
    missing, unexpected = layer.load_state_dict(
        {k[len(prefix) :]: v for k, v in full.items() if k.startswith(prefix)}, strict=False
    )
    allowed = ("self_attn.gate_proj", "moe.balance_bias")
    assert not unexpected and all(any(a in k for a in allowed) for k in missing), (
        missing,
        unexpected,
    )
    del full
    dev = torch.device("cuda:1")
    layer = layer.to(dev)

    # 3) project to the transplant width; split train / validation
    data = []
    for k, l in enumerate((la, lb)):
        X, Y = acts[l]
        X, Y = (X @ Q).to(dev), (Y @ Q).to(dev)
        data.append((k, X, Y))
    n_val = max(4, args.seqs // 8)
    cos, sin = RotaryEmbedding(tc.head_dim, tc.rope_theta)(
        torch.arange(args.seq_len, device=dev), torch.float32
    )

    def update_error(k: int, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        out = layer(X, cos, sin, None, k)[0]
        return (
            (out - Y).pow(2).sum() / (Y - X).pow(2).sum()
        ).sqrt()  # relative error of the update

    @torch.no_grad()
    def evaluate() -> list[float]:
        return [update_error(k, X[-n_val:], Y[-n_val:]).item() for k, X, Y in data]

    before = evaluate()
    opt = torch.optim.AdamW(layer.parameters(), lr=args.lr, weight_decay=0.0)
    n_train = args.seqs - n_val
    for step in range(args.steps):
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(0, n_train, (4,), device=dev)
        loss = sum(update_error(k, X[idx], Y[idx]) ** 2 for k, X, Y in data)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            print(f"step {step:4d} loss {loss.item():.4f}", flush=True)
    after = evaluate()

    print(f"\ncore layer {args.j} = donor ({la}, {lb}) | LoRA rank {args.rank}")
    print(f"update error  loop 0 (layer {la}): {before[0]:.3f} -> {after[0]:.3f}")
    print(f"update error  loop 1 (layer {lb}): {before[1]:.3f} -> {after[1]:.3f}")


if __name__ == "__main__":
    main()
