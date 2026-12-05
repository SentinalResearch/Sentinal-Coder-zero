"""Layer-by-layer fitting: train our layers to reproduce Qwen's layer updates, one Qwen forward
per step feeding every unit in this round (teacher forcing). Anneals top-k 8 -> 4 -> 2.

Unit = a dense block (prelude0/1, coda0/1) or a core layer (core0..11 = both of its passes:
loop 1 = donor layer 2+j, loop 2 = donor layer 14+j; the MoE is shared, attentions are not).
Pass p of our model = donor layer p (one-to-one transplant), in our 1280-wide basis: x = h @ Q.

    python scripts/fit_layers.py --units core0 core1 core2 --name r1
    CUDA_VISIBLE_DEVICES=1 python scripts/fit_layers.py --units core6 core7 core8 --name r3
    python scripts/fit_layers.py --units core0 --steps 20 --log-every 5 --name smoke   # quick test
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from sentinal import paths
from sentinal.donors import load_donor
from sentinal.engine.load import load_checkpoint


def unit_passes(u: str, cfg) -> tuple[str, int, list[tuple[int, int]]]:
    """'core3' -> ('core', 3, [(pass, loop), ...]). Pass number = donor layer number."""
    if u.startswith("prelude"):
        i = int(u[len("prelude") :])
        return "prelude", i, [(i, 0)]
    if u.startswith("coda"):
        i = int(u[len("coda") :])
        return "coda", i, [(cfg.n_prelude + cfg.n_core * cfg.max_loops + i, 0)]
    j = int(u[len("core") :])
    return "core", j, [(cfg.n_prelude + k * cfg.n_core + j, k) for k in range(cfg.max_loops)]


def unit_prefix(kind: str, idx: int) -> str:
    return f"core.layers.{idx}." if kind == "core" else f"{kind}.{idx}."


def top_k_at(step: int, total: int, k0: int, final_k: int) -> int:
    """k0 for the first 15% of steps, then final_k (keep each loop's experts; rescale=False)."""
    return k0 if step / total < 0.15 else final_k


def lr_at(step: int, total: int, peak: float, warmup: int = 50) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    f = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f)))  # cosine down to 10%


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--corpus", default=str(paths.DATA_ROOT / "fit" / "corpus_v0.bin"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--balance-rate", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--final-k", type=int, default=2)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True  # fp32 training, fast matmuls
    torch.backends.cudnn.allow_tf32 = True
    out_dir = paths.DATA_ROOT / "fit" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- our model on CPU (fp32 master weights), donor (bf16, frozen), basis Q
    model = load_checkpoint(args.ckpt, "cpu", dtype=torch.float32)  # stays on CPU
    cfg = model.cfg
    loop_emb = model.core.loop_emb.detach().to(dev)  # the one piece runs need
    Q = torch.load(Path(args.ckpt) / "Q.pt").to(dev)  # (1536, 1280)
    donor, _ = load_donor(args.donor, device=str(dev), dtype=torch.bfloat16)
    donor.eval().requires_grad_(False)

    units = [unit_passes(u, cfg) for u in args.units]
    needed = sorted({p for _, _, ps in units for p, _ in ps})  # donor layers to capture

    # ---- what trains: every parameter of the units, except the fixed loop bias
    model.requires_grad_(False)
    mods, params = {}, []
    for kind, idx, _ in units:
        mod = model.core.layers[idx] if kind == "core" else getattr(model, kind)[idx]
        mod.to(dev).train()
        mods[(kind, idx)] = mod
        for n, p in mod.named_parameters():
            if not n.endswith("loop_bias"):
                p.requires_grad_(True)
                params.append(p)
    print(
        f"training {sum(p.numel() for p in params) / 1e6:.1f}M params in {args.units}, "
        f"donor layers {needed}"
    )
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    # ---- capture each needed donor layer's input and output with hooks
    cap = {}

    def make_hook(l):
        def hook(mod, a, kw, out):
            h_in = a[0] if a else kw["hidden_states"]
            cap[l] = (h_in, out[0] if isinstance(out, tuple) else out)

        return hook

    for l in needed:
        donor.model.layers[l].register_forward_hook(make_hook(l), with_kwargs=True)

    # ---- data: random windows; last 1% of the corpus is validation
    corpus = np.memmap(args.corpus, dtype=np.uint32, mode="r")
    split = int(0.99 * len(corpus))
    rng = np.random.default_rng(0)

    def batch(lo, hi, g):
        s = g.integers(lo, hi - args.seq, size=args.batch)
        return torch.from_numpy(
            np.stack([corpus[i : i + args.seq] for i in s]).astype(np.int64)
        ).to(dev)

    val_ids = batch(split, len(corpus), np.random.default_rng(123))
    cos, sin = (t.to(dev) for t in model.rope(torch.arange(args.seq), torch.float32))

    def set_k(k):
        for (kind, idx), mod in mods.items():
            if kind == "core":
                mod.moe.top_k, mod.moe.routed_scale = k, k / cfg.top_k

    def run(kind, idx, loop, x):
        mod = mods[(kind, idx)]
        if kind != "core":
            return mod(x, cos, sin)
        if idx == 0:
            x = x + loop_emb[loop]  # as LoopedCore does
        return mod(x, cos, sin, None, loop)[0]

    def losses(ids, train: bool):
        """Relative update error per pass. With train=True, each pass runs its own backward
        right away (passes are independent), so only one pass's activations exist at a time."""
        with torch.no_grad():
            donor.model(input_ids=ids)  # fills cap via hooks
            xs = {l: (cap[l][0].float() @ Q, cap[l][1].float() @ Q) for l in needed}
            cap.clear()
        n = sum(len(ps) for _, _, ps in units)
        out = {}
        for kind, idx, ps in units:
            for p, loop in ps:
                x_in, x_out = xs[p]
                with torch.set_grad_enabled(train):
                    pred = run(kind, idx, loop, x_in) - x_in
                    tgt = x_out - x_in
                    rel = (pred - tgt).pow(2).sum() / tgt.pow(2).sum()
                if train:
                    (rel / n).backward()  # frees this pass's activations
                out[p] = rel.detach()
        return out

    log = (out_dir / "log.jsonl").open("w")
    t0 = time.time()
    for step in range(args.steps):
        k = top_k_at(step, args.steps, cfg.top_k, args.final_k)
        set_k(k)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr)
        opt.zero_grad(set_to_none=True)
        per_pass = losses(batch(0, split, rng), train=True)
        loss = sum(per_pass.values()) / len(per_pass)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        for (kind, idx), mod in mods.items():  # keep experts in use
            if kind == "core" and hasattr(mod.moe, "pop_load"):
                load = mod.moe.pop_load()
                if load is not None:
                    mod.moe.update_balance_bias(load, args.balance_rate)

        rec = {
            "step": step,
            "k": k,
            "lr": opt.param_groups[0]["lr"],
            "loss": loss.item(),
            "pass": {p: round(v.item(), 4) for p, v in per_pass.items()},
        }
        if step % args.val_every == 0 or step == args.steps - 1:
            rec["val"] = {p: round(v.item(), 4) for p, v in losses(val_ids, train=False).items()}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.log_every == 0 or "val" in rec:
            v = f"  val {rec['val']}" if "val" in rec else ""
            print(
                f"step {step:5d}  k={k}  loss {loss.item():.4f}  "
                f"{(time.time() - t0) / (step + 1):.2f}s/step{v}",
                flush=True,
            )

    # ---- save the fitted units (bf16), with full model key names for merging later
    sd = model.state_dict()
    keep = {
        n: t.detach().to("cpu", torch.bfloat16).contiguous()
        for n, t in sd.items()
        if any(n.startswith(unit_prefix(kind, idx)) for kind, idx, _ in units)
    }
    save_file(keep, str(out_dir / "units.safetensors"))
    (out_dir / "report.json").write_text(
        json.dumps(
            {
                "units": args.units,
                "steps": args.steps,
                "final_k": args.final_k,
                "lr": args.lr,
                "ckpt": args.ckpt,
                "corpus": args.corpus,
                "final_val": rec.get("val"),
                "minutes": round((time.time() - t0) / 60, 1),
            },
            indent=2,
        )
    )
    print("->", out_dir)


if __name__ == "__main__":
    main()
