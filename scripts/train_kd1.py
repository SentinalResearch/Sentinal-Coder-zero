"""End-to-end KD on ONE GPU from the cached teacher: bf16 student + 8-bit AdamW (stochastic rounding),
activation checkpointing, no teacher on the GPU, no GPU-to-GPU traffic. Run two arms at once:

    CUDA_VISIBLE_DEVICES=0 python scripts/train_kd1.py --init c0-day0-fim --k-schedule 8:0,4:0.3 --name kdA
    CUDA_VISIBLE_DEVICES=1 python scripts/train_kd1.py --init c0-fit-k4 --k-schedule 4:0 --name kdB
    CUDA_VISIBLE_DEVICES=0 python scripts/train_kd1.py --init c0-fit-k2 --k-schedule 2:0 --name kdC
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributed._composable import checkpoint as act_checkpoint
from torchao.optim import AdamW8bit

from sentinal import paths
from sentinal.engine.load import load_checkpoint
from sentinal.train.kd import (
    k_at,
    lr_at,
    parse_k_schedule,
    save_kd_checkpoint,
    sparse_kd_loss,
    student_hidden,
)


class TeacherCache:
    """Teacher top-K for fixed corpus chunks, from the files cache_teacher.py wrote."""

    def __init__(self, folder: Path):
        self.parts = []
        for meta in sorted(folder.glob("meta_*.json")):
            m = json.loads(meta.read_text())
            p = meta.stem.split("_")[1]
            self.parts.append(
                (
                    m["lo"],
                    m["hi"],
                    np.load(folder / f"vals_{p}.npy", mmap_mode="r"),
                    np.load(folder / f"idx_{p}.npy", mmap_mode="r"),
                )
            )
            self.n, self.seq, self.topk = m["n_chunks"], m["seq"], m["topk"]
        assert sum(hi - lo for lo, hi, _, _ in self.parts) == self.n, "teacher cache incomplete"

    def get(self, chunks):
        v, i = [], []
        for c in chunks:
            for lo, hi, vals, idx in self.parts:
                if lo <= c < hi:
                    v.append(vals[c - lo])
                    i.append(idx[c - lo].astype(np.int64))
        return torch.from_numpy(np.stack(v)), torch.from_numpy(np.stack(i))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--k-schedule", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--corpus", default=str(paths.DATA_ROOT / "fit" / "corpus_v0_student.bin"))
    ap.add_argument("--cache", default=str(paths.DATA_ROOT / "kd" / "teacher_top64"))
    ap.add_argument("--tokens", type=float, default=40e6)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--balance-rate", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda:0")  # pick the GPU with CUDA_VISIBLE_DEVICES
    init = paths.CHECKPOINTS / args.init
    model = load_checkpoint(init, str(dev), dtype=torch.bfloat16)
    cfg = model.cfg
    mtp_sd = {k: v.to("cpu") for k, v in model.state_dict().items() if k.startswith("mtp.")}
    model.mtp = None
    for n, p in model.named_parameters():
        if n.endswith("loop_bias") or ".exit_gate." in n:
            p.requires_grad_(False)
    for block in list(model.prelude) + list(model.core.layers) + list(model.coda):
        act_checkpoint(block)  # recompute in backward
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW8bit(
        params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, bf16_stochastic_round=True
    )

    cache = TeacherCache(Path(args.cache))
    corpus = np.memmap(args.corpus, dtype=np.uint32, mode="r")
    seq, n_train = cache.seq, int(0.99 * cache.n)
    order = np.random.default_rng(args.seed).permutation(n_train)  # same order for every arm
    val_chunks = list(range(n_train, min(cache.n, n_train + 8)))
    per_step = args.micro * args.accum
    total = min(int(args.tokens // (per_step * seq)), len(order) // per_step)
    schedule = parse_k_schedule(args.k_schedule)
    print(
        f"{args.name}: init {args.init}, k {args.k_schedule}, {total} steps x {per_step * seq} tokens, "
        f"{sum(p.numel() for p in params) / 1e6:.0f}M trainable",
        flush=True,
    )

    def batch(chunks):
        ids = torch.from_numpy(
            np.stack([corpus[c * seq : (c + 1) * seq] for c in chunks]).astype(np.int64)
        )
        tv, ti = cache.get(chunks)
        return (
            ids.to(dev, non_blocking=True),
            tv.to(dev, non_blocking=True),
            ti.to(dev, non_blocking=True),
        )

    def loss_of(ids, tv, ti):
        h = student_hidden(model, ids, cfg.max_loops)[:, :-1].reshape(-1, cfg.d_model)
        K = tv.shape[-1]
        return sparse_kd_loss(
            h,
            model.lm_head.weight,
            tv[:, :-1].reshape(-1, K),
            ti[:, :-1].reshape(-1, K),
            ids[:, 1:].reshape(-1),
        )

    def set_k(k):
        for moe in model.moe_layers():
            moe.top_k, moe.routed_scale = k, k / cfg.top_k

    def save(tag, k, step):
        save_kd_checkpoint(
            model.state_dict(),
            cfg,
            k,
            mtp_sd,
            init,
            paths.CHECKPOINTS / f"{args.name}-{tag}",
            {**vars(args), "step": step, "top_k": k},
        )
        print(f"  saved {args.name}-{tag}", flush=True)

    log = (paths.DATA_ROOT / "runs" / f"{args.name}.jsonl").open("w")
    t0, ptr = time.time(), 0
    for step in range(total):
        k = k_at(schedule, step, total)
        set_k(k)
        lr = lr_at(step, total, args.lr, args.warmup)
        for g in opt.param_groups:
            if isinstance(g["lr"], torch.Tensor):
                g["lr"].fill_(lr)  # torchao: update the value in place
            else:
                g["lr"] = lr
        ts, kl_s, ce_s = time.time(), 0.0, 0.0
        for _ in range(args.accum):
            kl, ce = loss_of(*batch(order[ptr : ptr + args.micro]))
            ptr += args.micro
            ((kl + args.ce_weight * ce) / args.accum).backward()
            kl_s += kl.item() / args.accum
            ce_s += ce.item() / args.accum
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        for moe in model.moe_layers():
            if hasattr(moe, "pop_load"):
                load = moe.pop_load()
                if isinstance(load, torch.Tensor):
                    moe.update_balance_bias(load, args.balance_rate)

        rec = {
            "step": step,
            "k": k,
            "lr": lr,
            "kl": kl_s,
            "ce": ce_s,
            "gnorm": float(gnorm),
            "tok_s": per_step * seq / (time.time() - ts),
            "mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30,
        }
        if step % args.eval_every == 0 or step == total - 1:
            with torch.no_grad():
                res = [
                    loss_of(*batch(val_chunks[i : i + args.micro]))
                    for i in range(0, len(val_chunks), args.micro)
                ]
            rec["val_kl"] = sum(r[0].item() for r in res) / len(res)
            rec["val_ce"] = sum(r[1].item() for r in res) / len(res)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 25 == 0 or "val_kl" in rec:
            v = f"  | val kl {rec['val_kl']:.4f} ce {rec['val_ce']:.3f}" if "val_kl" in rec else ""
            print(
                f"step {step:5d}/{total} k={k} kl {kl_s:.4f} ce {ce_s:.3f} gn {rec['gnorm']:.2f} "
                f"{rec['tok_s'] / 1000:.1f}k tok/s {rec['mem_gb']:.1f}GB{v}",
                flush=True,
            )
        if args.save_every and step and step % args.save_every == 0:
            save("latest", k, step)
    save("final", k, step)
    print(f"done in {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
