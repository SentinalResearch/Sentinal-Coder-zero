"""Phase 2, step 4: train the thinking path (planner + drafter), trunk frozen.

Same script for Sentinal (c0w-plan-day0, plan_mode=branches) and the control
(c0w-adapter-day0, plan_mode=adapter: same module and budget, never sees branches).
Run one per GPU with the same --seed: same chunks, same order, same masks.

Losses
  main    CE on the real next token, with the (masked) donor branches as the plan
  draft1  drafter head1 imitates the donor's top-3 for t+1 (soft target over the 3)
  draft2  drafter head2 predicts each donor branch's continuation (donor candidates fed in)
Plan masking: a token loses all branches with prob --mask-all, else each branch with
prob --mask-branch. Fully masked tokens get exactly zero from the planner, so the
"no plan" model is the frozen base and is evaluated once.
"""

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torchao.optim import AdamW8bit

from sentinal.engine.load import load_checkpoint

BRANCH_FILES = (
    ("cand", np.int32),
    ("cand_lp", np.float16),
    ("next", np.int32),
    ("next_lp", np.float16),
)
NEW = ("planner.", "drafter.")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--branches", default="/data/phase2/branches_v0")
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--mask-all", type=float, default=0.3)
    ap.add_argument("--mask-branch", type=float, default=0.2)
    ap.add_argument("--w-draft", type=float, default=0.5)
    ap.add_argument("--eval-chunks", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


class Data:
    def __init__(self, args):
        meta = json.loads((Path(args.branches) / "meta.json").read_text())
        self.T, self.K, n = meta["seq_len"], meta["k"], meta["n_chunks"]
        if meta["corpus"] != args.corpus:
            print(f"WARNING: branches were built on {meta['corpus']}, training on {args.corpus}")
        shape = (n, self.T, self.K)
        self.br = {
            name: np.memmap(Path(args.branches) / f"{name}.bin", dtype=dt, mode="r", shape=shape)
            for name, dt in BRANCH_FILES
        }
        empty = int((np.abs(np.asarray(self.br["cand_lp"])).reshape(n, -1).max(1) == 0).sum())
        assert empty == 0, f"{empty} chunks of the branch cache were never written"
        for dt in (np.uint32, np.uint16):
            tok = np.memmap(args.corpus, dtype=dt, mode="r")
            if int(np.asarray(tok[:1_000_000]).max()) < 49152:
                self.tok = tok
                break
        self.train_ids = np.arange(0, n - args.eval_chunks)
        self.eval_ids = np.arange(n - args.eval_chunks, n)
        self.device = args.device

    def batch(self, ids):
        T = self.T
        x = np.stack([np.asarray(self.tok[c * T : (c + 1) * T]) for c in ids]).astype(np.int64)
        b = {"x": torch.from_numpy(x).to(self.device)}
        for name, dt in BRANCH_FILES:
            a = torch.from_numpy(np.stack([np.asarray(self.br[name][c]) for c in ids]))
            b[name] = (a.long() if dt == np.int32 else a.float()).to(self.device)
        return b


def branches(b):
    return {k: b[k] for k in ("cand", "cand_lp", "next", "next_lp")}


def plan_mask(b, args, gen):
    B, T, K = b["cand"].shape
    all_off = torch.rand(B, T, 1, device=b["cand"].device, generator=gen) < args.mask_all
    br_off = torch.rand(B, T, K, device=b["cand"].device, generator=gen) < args.mask_branch
    return ~(all_off | br_off)


def losses(model, b, keep):
    out = model(b["x"], plan=branches(b), plan_keep=keep)
    V = out["logits"].shape[-1]
    main = F.cross_entropy(out["logits"][:, :-1].float().reshape(-1, V), b["x"][:, 1:].reshape(-1))

    h1 = out["h_loop1"]  # frozen, no grad
    lp1 = model.ending(model.drafter.first(h1)).float().log_softmax(-1)  # (B,T,V)
    q = b["cand_lp"].softmax(-1)  # donor top-3, renormalised
    draft1 = -(q * lp1.gather(-1, b["cand"])).sum(-1).mean()
    d2 = model.ending(model.drafter.second(h1, model.embed_tokens(b["cand"]))).float()
    draft2 = F.cross_entropy(d2.reshape(-1, V), b["next"].reshape(-1))
    return main, draft1, draft2


@torch.no_grad()
def evaluate(model, data, args, use_plan=True):
    """Mean CE (nats/token) on held-out chunks, and drafter head1 top-3 hit on the real next token."""
    ce, hit, n = 0.0, 0, 0
    for i in range(0, len(data.eval_ids), args.batch):
        b = data.batch(data.eval_ids[i : i + args.batch])
        y = b["x"][:, 1:]
        keep = None if use_plan else torch.zeros_like(b["cand"], dtype=torch.bool)
        out = model(b["x"], plan=branches(b), plan_keep=keep)
        V = out["logits"].shape[-1]
        ce += F.cross_entropy(
            out["logits"][:, :-1].float().reshape(-1, V), y.reshape(-1), reduction="sum"
        ).item()
        top3 = model.ending(model.drafter.first(out["h_loop1"])).topk(3, dim=-1).indices[:, :-1]
        hit += (top3 == y[..., None]).any(-1).sum().item()
        n += y.numel()
    return ce / n, hit / n


def lr_at(step, total, args):
    if step < args.warmup:
        return args.lr * step / args.warmup
    p = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def set_lr(opt, lr):
    for g in opt.param_groups:
        if torch.is_tensor(g["lr"]):
            g["lr"].fill_(lr)
        else:
            g["lr"] = lr


def save(model, args, final=False):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    save_file(
        {k: v.contiguous() for k, v in sd.items() if k.startswith(NEW)},
        str(out / "plan_weights.safetensors"),
    )
    if final:
        save_file({k: v.contiguous() for k, v in sd.items()}, str(out / "model.safetensors"))
        shutil.copy(Path(args.init) / "config.yaml", out / "config.yaml")


def main():
    args = parse()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_checkpoint(args.init, args.device).eval()
    assert model.planner is not None, "init checkpoint has no planner (run add_planner.py)"
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(NEW))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW8bit(params, lr=args.lr, weight_decay=0.0, bf16_stochastic_round=True)

    data = Data(args)
    order = np.random.default_rng(args.seed).permutation(
        np.tile(data.train_ids, math.ceil(args.epochs))
    )[: int(len(data.train_ids) * args.epochs)]
    total = len(order) // args.batch
    gen = torch.Generator(device=args.device).manual_seed(args.seed)
    print(
        f"{model.planner.mode}: {sum(p.numel() for p in params) / 1e6:.1f}M trainable, "
        f"{total} steps x {args.batch} x {data.T} tokens"
    )

    base, _ = evaluate(model, data, args, use_plan=False)
    print(f"frozen base (no plan): {base:.4f} nats/token")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(args.out) / "log.csv", "w", newline="")
    log = csv.writer(logf)
    log.writerow(["step", "main", "draft1", "draft2", "lr", "eval_ce", "gain", "draft_hit3"])

    t0, run = time.time(), np.zeros(3)
    m = a1 = a2 = float("nan")  # last printed averages (logged at eval time)
    for step in range(1, total + 1):
        b = data.batch(order[(step - 1) * args.batch : step * args.batch])
        main_l, d1, d2 = losses(model, b, plan_mask(b, args, gen))
        loss = main_l + args.w_draft * (d1 + d2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        lr = lr_at(step, total, args)
        set_lr(opt, lr)
        opt.step()
        run += [main_l.item(), d1.item(), d2.item()]

        if step % 50 == 0:
            rate = step / (time.time() - t0)
            m, a1, a2 = run / 50
            run[:] = 0
            print(
                f"step {step}/{total}  main {m:.4f}  draft1 {a1:.3f}  draft2 {a2:.3f}  lr {lr:.1e}  "
                f"{rate * args.batch * data.T / 1e3:.1f}k tok/s  ETA {(total - step) / rate / 60:.0f} min"
            )
        if step % args.eval_every == 0 or step == total:
            ce, hit3 = evaluate(model, data, args)
            gain = base - ce
            print(
                f"  eval: {ce:.4f} nats/token  gain over base {gain:+.4f} ({gain / base:+.2%})  "
                f"drafter t+1 top-3 hit {hit3:.3f}"
            )
            log.writerow(
                [
                    step,
                    f"{m:.4f}",
                    f"{a1:.4f}",
                    f"{a2:.4f}",
                    f"{lr:.2e}",
                    f"{ce:.4f}",
                    f"{gain:.4f}",
                    f"{hit3:.4f}",
                ]
            )
            logf.flush()
            save(model, args)
    save(model, args, final=True)
    print(f"done; checkpoint in {args.out}")


if __name__ == "__main__":
    main()
