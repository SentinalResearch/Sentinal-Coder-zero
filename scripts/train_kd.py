"""End-to-end KD on both GPUs (FSDP2). Student = a Coder-0 checkpoint, teacher = Qwen2.5-Coder-1.5B.

torchrun --nproc_per_node 2 scripts/train_kd.py --start c0-day0-fim --k-schedule 8:0,4:0.3 --name kdA
torchrun --nproc_per_node 2 scripts/train_kd.py --start c0-fit-k4 --k-schedule 4:0 --name kdB
torchrun --nproc_per_node 2 scripts/train_kd.py --start c0-fit-k2 --k-schedule 2:0 --name kdC
torchrun --nproc_per_node 2 scripts/train_kd.py --start c0-fit-k4 --k-schedule 4:0 --tokens 2e5 --name smoke
"""

import argparse
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed._composable import checkpoint as act_checkpoint
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from sentinal import paths
from sentinal.config import save_yaml
from sentinal.engine.load import load_checkpoint
from sentinal.train.kd import KDStudent, k_at, lr_at, parse_k_schedule
from sentinal.train.teacher import Teacher


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="checkpoint folder name in /data/checkpoints")
    ap.add_argument("--k-schedule", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--corpus", default=str(paths.DATA_ROOT / "fit" / "corpus_v0_student.bin"))
    ap.add_argument("--tokens", type=float, default=40e6, help="training tokens, all GPUs together")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--micro", type=int, default=2, help="sequences per GPU per micro-step")
    ap.add_argument("--accum", type=int, default=4, help="micro-steps per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--ce-weight", type=float, default=0.1)
    ap.add_argument("--balance-rate", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- processes: one per GPU
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    dev = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    main_rank = rank == 0
    say = (lambda *a: print(*a, flush=True)) if main_rank else (lambda *a: None)

    # ---- student: fp32 master weights, MTP head set aside (not trained in this pilot)
    start = paths.CHECKPOINTS / args.init
    model = load_checkpoint(start, "cpu", dtype=torch.float32)
    cfg = model.cfg
    mtp_sd = {
        k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if k.startswith("mtp.")
    }
    model.mtp = None
    for n, p in model.named_parameters():  # fixed parts stay fixed
        if n.endswith("loop_bias") or ".exit_gate." in n:
            p.requires_grad_(False)
    model.to(dev).train()

    # ---- split across GPUs: each block is one FSDP unit, recomputed in backward
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in list(model.prelude) + list(model.core.layers) + list(model.coda):
        act_checkpoint(block)
        fully_shard(block, mp_policy=mp)
    student = KDStudent(model)
    fully_shard(student, mp_policy=mp)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    torch.cuda.empty_cache()

    # ---- teacher: full copy on each GPU, predicting over our 49,152 tokens
    vocab_dir = paths.TRANSPLANT / f"{args.donor}-vocab{cfg.vocab_size}"
    teacher = Teacher(args.donor, torch.load(vocab_dir / "kept_old_ids.pt"), dev, shard=True)

    # ---- data: each GPU samples its own windows; last 1% of the corpus is validation
    corpus = np.memmap(args.corpus, dtype=np.uint32, mode="r")
    split = int(0.99 * len(corpus))
    rng = np.random.default_rng(args.seed * 100 + rank)

    def windows(n, lo, hi, g):
        s = g.integers(lo, hi - args.seq, size=n)
        return torch.from_numpy(
            np.stack([corpus[i : i + args.seq] for i in s]).astype(np.int64)
        ).to(dev)

    val = [
        windows(args.micro, split, len(corpus), np.random.default_rng(1000 + rank))
        for _ in range(4)
    ]
    schedule = parse_k_schedule(args.k_schedule)
    tok_per_step = world * args.micro * args.accum * args.seq
    total = int(args.tokens // tok_per_step)
    say(
        f"{args.name}: start {args.init}, k {args.k_schedule}, {total} steps x {tok_per_step} tokens, "
        f"{sum(p.numel() for p in params) / 1e6:.0f}M trainable params (sharded over {world} GPUs)"
    )

    def set_k(k):
        for moe in model.moe_layers():
            moe.top_k, moe.routed_scale = k, k / cfg.top_k  # rescale=False, as in fitting

    def mean_all(x: float) -> float:
        t = torch.tensor([x], device=dev)
        dist.all_reduce(t)
        return t.item() / world

    def _sparse_chunk(h, W, tv, ti, y):
        s_lp = F.linear(h, W).float().log_softmax(-1)
        t_lp = tv.float()  # teacher top-K log-probs
        kl = (t_lp.exp() * (t_lp - s_lp.gather(-1, ti))).sum()  # KL over the teacher's top K
        ce = F.nll_loss(s_lp, y, reduction="sum")
        return kl, ce

    def sparse_kd_loss(h, W, t_lp, t_idx, targets, chunk: int = 512):
        """Like kd_loss, but the teacher is given as its top-K log-probs (N, K) and token ids (N, K)."""
        N = h.shape[0]
        kl = ce = h.new_zeros((), dtype=torch.float32)
        for i in range(0, N, chunk):
            a, b = checkpoint(
                _sparse_chunk,
                h[i : i + chunk],
                W,
                t_lp[i : i + chunk],
                t_idx[i : i + chunk],
                targets[i : i + chunk],
                use_reentrant=False,
            )
            kl, ce = kl + a, ce + b
        return kl / N, ce / N

    def student_hidden(m, ids, n_loops: int):
        """The model's forward up to the final norm (no LM head, no MTP)."""
        T = ids.shape[1]
        x = m.embed_tokens(ids)
        cos, sin = m.rope(torch.arange(T, device=ids.device), x.dtype)
        for block in m.prelude:
            x = block(x, cos, sin)
        x, _ = m.core(x, cos, sin, n_loops)
        for block in m.coda:
            x = block(x, cos, sin)
        return m.norm(x)

    def save_kd_checkpoint(sd, cfg, k, mtp_sd, init_dir, out_dir, report):
        """Save in the engine's format: bf16 weights with this k baked into the experts, the untouched
        MTP head put back, config with top_k = k, the basis Q, and a report."""
        import json
        import shutil
        from pathlib import Path

        from safetensors.torch import save_file

        from sentinal.config import save_yaml

        sd = {n: t.detach().to("cpu", torch.bfloat16).contiguous() for n, t in sd.items()}
        scale = k / cfg.top_k
        for n in sd:
            if n.endswith("moe.experts.down"):
                sd[n] = (sd[n].float() * scale).to(torch.bfloat16)
        sd.update(mtp_sd)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
        save_yaml(type(cfg)(**{**vars(cfg), "top_k": k}), out_dir / "config.yaml")
        if (Path(init_dir) / "Q.pt").exists():  # optional
            shutil.copy(Path(init_dir) / "Q.pt", out_dir / "Q.pt")
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))

    def save(tag: str, k: int):
        sd = get_model_state_dict(
            student, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
        if not main_rank:
            return
        sd = {n.removeprefix("m."): t.to(torch.bfloat16).contiguous() for n, t in sd.items()}
        scale = k / cfg.top_k  # bake this k into the experts
        for n in sd:
            if n.endswith("moe.experts.down"):
                sd[n] = (sd[n].float() * scale).to(torch.bfloat16)
        sd.update(mtp_sd)
        out = paths.CHECKPOINTS / f"{args.name}-{tag}"
        out.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
        c = type(cfg)(**{**vars(cfg), "top_k": k})
        save_yaml(c, out / "config.yaml")
        if (start / "Q.pt").exists():  # optional
            shutil.copy(start / "Q.pt", out / "Q.pt")
        (out / "report.json").write_text(
            json.dumps({**vars(args), "step": step, "top_k": k}, indent=2)
        )
        say(f"  saved {out}")

    log = (paths.DATA_ROOT / "runs" / f"{args.name}.jsonl").open("w") if main_rank else None
    t0 = time.time()
    for step in range(total):
        k = k_at(schedule, step, total)
        set_k(k)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, args.lr, args.warmup)
        ts = time.time()
        kl_sum = ce_sum = 0.0
        for micro in range(args.accum):
            ids = windows(args.micro, 0, split, rng)
            kl, ce = student(ids, teacher.logits(ids), cfg.max_loops)
            ((kl + args.ce_weight * ce) / args.accum).backward()
            kl_sum += kl.item() / args.accum
            ce_sum += ce.item() / args.accum
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        for moe in model.moe_layers():  # balance experts, same on all GPUs
            if hasattr(moe, "pop_load"):
                load = moe.pop_load()
                if isinstance(load, torch.Tensor):
                    dist.all_reduce(load)
                    moe.update_balance_bias(load, args.balance_rate)

        rec = {
            "step": step,
            "k": k,
            "lr": opt.param_groups[0]["lr"],
            "kl": mean_all(kl_sum),
            "ce": mean_all(ce_sum),
            "gnorm": float(gnorm),
            "tok_s": tok_per_step / (time.time() - ts),
            "mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30,
        }
        if step % args.eval_every == 0 or step == total - 1:
            with torch.no_grad():
                vk, vc = zip(*(student(v, teacher.logits(v), cfg.max_loops) for v in val))
            rec["val_kl"] = mean_all(sum(x.item() for x in vk) / len(vk))
            rec["val_ce"] = mean_all(sum(x.item() for x in vc) / len(vc))
        if main_rank:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % 25 == 0 or "val_kl" in rec:
            v = f"  | val kl {rec['val_kl']:.4f} ce {rec['val_ce']:.3f}" if "val_kl" in rec else ""
            say(
                f"step {step:5d}/{total} k={k} kl {rec['kl']:.4f} ce {rec['ce']:.3f} "
                f"gn {rec['gnorm']:.2f} {rec['tok_s'] / 1000:.1f}k tok/s {rec['mem_gb']:.1f}GB{v}"
            )
        if args.save_every and step and step % args.save_every == 0:
            save("latest", k)
    save("final", k)
    say(f"done in {(time.time() - t0) / 3600:.2f} h")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
