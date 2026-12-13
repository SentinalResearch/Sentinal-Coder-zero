"""Imitate: training-free correction of the expert down weights, so top-k behaves like all 8 experts.

For every core layer and loop, in execution order (loop 0: layers 0..n-1, then loop 1, ...):
  teacher = the same checkpoint with all of the loop's experts and exactly uniform mixing
            (= the dense donor FFN; the regrouping is exact, audit finding 5)
  student = the checkpoint at top-k (helper + k-1 routed), every earlier layer/loop already corrected
  1. run both on calibration chunks up to this layer/loop (the forward stops there)
  2. target for the student's FFN output, on the student's OWN input x_s:
        local  = teacher FFN applied to x_s (what all experts would add)
        stream = teacher residual after this FFN - student residual before it (also repairs inherited drift)
        target = local + carry * (stream - local)      carry 0 = GPTQ-style local fit, 1 = full stream match
  3. the student's FFN output is linear in the down weights of the loop's experts:
        y = sum over kept e of  w_e * down_e @ act_e(x)
     so all of them are solved at once: ridge regression pulled toward the current weights,
     ridge strength picked on held-out calibration tokens (never worse than no change).
  4. write the new down weights into the student, go to the next layer/loop.
Untouched: router, gate/up, helper selection, attention, prelude/coda. Only experts.down changes.
Mixing weights: whatever MoE.forward does at inference (router probs renormalised * routed_scale),
read straight from the model, so the fit matches inference exactly.

  python scripts/imitate_topk.py --ckpt /data/checkpoints/c0w-rebuilt --out /data/checkpoints/c0w-imitate-k3 \
      --calib /data/calib_v1/calib.bin --eval /data/calib_v1/eval.bin --k 3 --device cuda:1
  quick smoke: add --calib-chunks 32 --max-units 2 --eval-chunks 16
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from sentinal.engine.load import load_checkpoint


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-rebuilt")
    ap.add_argument("--out", default="/data/checkpoints/c0w-imitate-k3")
    ap.add_argument("--calib", default="/data/calib_v1/calib.bin")
    ap.add_argument("--eval", default="/data/calib_v1/eval.bin")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--k", type=int, default=3, help="experts per token, helper included")
    ap.add_argument("--calib-chunks", type=int, default=1024, help="1024 x 1024 = ~1M tokens")
    ap.add_argument("--eval-chunks", type=int, default=119)
    ap.add_argument("--batch", type=int, default=4, help="chunks per forward")
    ap.add_argument(
        "--val-frac", type=float, default=0.1, help="calibration chunks held out to pick the ridge"
    )
    ap.add_argument(
        "--carry",
        type=float,
        default=0.5,
        help="0 = local fit only, 1 = match the teacher's stream",
    )
    ap.add_argument(
        "--ridges", default="1e-4,1e-3,1e-2,1e-1,1", help="relative to mean diag of the Gram matrix"
    )
    ap.add_argument(
        "--max-units",
        type=int,
        default=None,
        help="fit only the first N layer/loop units (smoke test)",
    )
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


# ----------------------------------------------------------------------------- data
def load_corpus(path, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(path, dtype=dt, mode="r")
        if int(np.asarray(data[:1_000_000]).max()) < vocab:
            return data
    raise ValueError(f"cannot tell the dtype of {path}")


def batches(data, n_chunks, T, B, dev):
    total = len(data) // T
    ids = np.linspace(0, total - 1, min(n_chunks, total)).astype(int)  # spread over the whole file
    for s in range(0, len(ids), B):
        rows = [np.asarray(data[c * T : (c + 1) * T]).astype(np.int64) for c in ids[s : s + B]]
        yield torch.from_numpy(np.stack(rows)).to(dev)


# ----------------------------------------------------------------------------- MoE pieces
class Stop(Exception):
    """Raised inside the forward once the unit being fitted has been recorded."""


def own_experts(moe, n_loops):
    """Each loop's own experts (rebuilt models: loop_bias +10 on own, -10 on the other loop's)."""
    lb = moe.loop_bias.detach().float()
    assert (lb.max(0).values - lb.min(0).values).abs().max() > 0, (
        "experts are shared across loops (loop_bias is flat): this script assumes one expert set per loop"
    )
    loop_of = lb.argmax(0).tolist()
    return [[e for e, l in enumerate(loop_of) if l == k] for k in range(n_loops)]


def act(ex, e, x):
    """SwiGLU hidden activation of expert e (before down), in fp32."""
    return (F.silu(F.linear(x, ex.gate[e])) * F.linear(x, ex.up[e])).float()


def route(moe, flat, memory, loop_idx):
    """Same routing as MoE.forward: fp32 logits, balance bias on the pick only, renormalised weights."""
    logits = moe.router(flat).float() + moe.loop_bias[loop_idx].float()
    if moe.routing_memory and memory is not None:
        logits = logits + memory.float() @ moe.mem_proj.float().T
    probs = logits.softmax(-1)
    idx = torch.topk(logits + moe.balance_bias.float(), moe.top_k, dim=-1).indices
    w = probs.gather(-1, idx)
    w = w / w.sum(-1, keepdim=True) * moe.routed_scale
    return probs, idx, w


def new_memory(moe, flat, memory):
    if not moe.routing_memory:
        return None
    a = torch.sigmoid(moe.mem_alpha.float())
    p = moe.router(flat).float().softmax(-1)
    prev = memory if memory is not None else torch.zeros_like(p)
    return a * prev + (1 - a) * p


def shared_out(moe, flat):
    out = torch.zeros(flat.shape, dtype=torch.float32, device=flat.device)
    for s in moe.shared:
        out += s(flat).float()
    return out


def dense_ffn(moe, flat, own):
    """All of the loop's experts, exactly uniform mixing (+ shared modules), fp32."""
    out = shared_out(moe, flat)
    acc = torch.zeros_like(out)
    for e in own:
        acc += moe.experts.forward_one(e, flat).float()
    return out + acc / len(own)


class Rec:
    """Shared state of the hooks: which unit is being fitted, and what was recorded there."""

    def __init__(self):
        self.target = None  # (loop, layer) or None
        self.xmid = {}  # layer -> residual entering the FFN (pre-norm), latest call
        self.got = None


def instrument(model, rec, own, teacher):
    for i, layer in enumerate(model.core.layers):

        def pre(m, args, i=i):
            rec.xmid[i] = args[0]

        layer.post_attention_layernorm.register_forward_pre_hook(pre)
        moe = layer.moe
        orig = moe.forward

        def fwd(x, memory=None, loop_idx=0, moe=moe, orig=orig, i=i):
            B, T, D = x.shape
            flat = x.reshape(-1, D)
            here = rec.target == (loop_idx, i)
            if teacher:
                probs, _, _ = route(moe, flat, memory, loop_idx)
                y = dense_ffn(moe, flat, own[i][loop_idx])
                if here:
                    rec.got = dict(stream=rec.xmid[i].reshape(-1, D).float() + y)
                    raise Stop
                return y.to(x.dtype).reshape(B, T, D), new_memory(moe, flat, memory), probs
            out = orig(x, memory, loop_idx)  # the real inference path
            if here:
                _, idx, w = route(moe, flat, memory, loop_idx)
                rec.got = dict(x=flat, xmid=rec.xmid[i].reshape(-1, D).float(), idx=idx, w=w)
                raise Stop
            return out

        moe.forward = fwd


def run_to(model, rec, x, unit):
    rec.target, rec.got = unit, None
    try:
        model(x)
    except Stop:
        pass
    rec.target = None
    assert rec.got is not None, f"unit {unit} was never reached"
    return rec.got


# ----------------------------------------------------------------------------- fitting one unit
def features(ex, own, x, idx, w):
    """Z (N, len(own)*H): block j holds w * act_j(x) where expert own[j] is kept, else 0.
    Also returns the fixed contribution of kept experts that are not this loop's own (normally none)."""
    N, H = x.shape[0], ex.down.shape[-1]
    pos = {e: j for j, e in enumerate(own)}
    Z = torch.zeros(N, len(own) * H, device=x.device, dtype=torch.float32)
    fixed = torch.zeros(N, x.shape[1], device=x.device, dtype=torch.float32)
    for slot in range(idx.shape[1]):
        col = idx[:, slot]
        for e in col.unique().tolist():
            tok = (col == e).nonzero().squeeze(1)
            if e in pos:
                j = pos[e]
                Z[tok, j * H : (j + 1) * H] = act(ex, e, x[tok]) * w[tok, slot, None]
            else:
                fixed[tok] += ex.forward_one(e, x[tok]).float() * w[tok, slot, None]
    return Z, fixed


def fit_unit(student, teacher, rs, rt, unit, own, args, dev):
    k, i = unit
    smoe, tmoe = student.core.layers[i].moe, teacher.core.layers[i].moe
    ex, ow = smoe.experts, own[i][k]
    H, D = ex.down.shape[-1], ex.down.shape[1]
    Fd = len(ow) * H
    acc = {
        s: dict(
            G=torch.zeros(Fd, Fd, device=dev, dtype=torch.float64),
            C=torch.zeros(Fd, D, device=dev, dtype=torch.float64),
            rr=0.0,
            n=0,
        )
        for s in ("fit", "val")
    }
    total = len(args.calib_data) // args.seq_len
    n_batches = -(-min(args.calib_chunks, total) // args.batch)
    assert n_batches >= 2, "need at least 2 calibration batches (one is held out)"
    every = max(2, min(round(1 / args.val_frac), n_batches))  # every N-th batch is held out
    with torch.no_grad():
        for b, x in enumerate(
            batches(args.calib_data, args.calib_chunks, args.seq_len, args.batch, dev)
        ):
            t = run_to(teacher, rt, x, unit)
            s = run_to(student, rs, x, unit)
            local = dense_ffn(tmoe, s["x"], ow)  # original weights (teacher is never edited)
            target = local + args.carry * (t["stream"] - s["xmid"] - local)
            Z, fixed = features(ex, ow, s["x"], s["idx"], s["w"])
            R = target - shared_out(smoe, s["x"]) - fixed
            a = acc["val" if b % every == every - 1 else "fit"]
            a["G"] += (Z.T @ Z).double()
            a["C"] += (Z.T @ R).double()
            a["rr"] += float((R.double() ** 2).sum())
            a["n"] += Z.shape[0]
    W0 = torch.cat([ex.down[e].detach().float().T for e in ow]).double()  # (Fd, D)

    def err(W, a):  # sum of squared residuals
        return float((W * (a["G"] @ W)).sum() - 2 * (W * a["C"]).sum() + a["rr"])

    def solve(a, lam):
        scale = a["G"].diagonal().mean()
        A = a["G"] + lam * scale * torch.eye(Fd, device=dev, dtype=torch.float64)
        return torch.linalg.solve(A, a["C"] + lam * scale * W0)

    v = acc["val"]
    base = err(W0, v)
    trials = {lam: err(solve(acc["fit"], lam), v) for lam in map(float, args.ridges.split(","))}
    lam, best = min(trials.items(), key=lambda kv: kv[1])
    rep = dict(
        unit=f"loop{k}/layer{i}",
        tokens_fit=acc["fit"]["n"],
        tokens_val=v["n"],
        val_rel_err_before=base / v["rr"],
        val_rel_err_after=min(best, base) / v["rr"],
        ridge=lam,
    )
    if best < base:  # keep the old weights if nothing helps
        both = dict(G=acc["fit"]["G"] + v["G"], C=acc["fit"]["C"] + v["C"])
        W = solve(both, lam)
        with torch.no_grad():
            for j, e in enumerate(ow):
                ex.down[e].copy_(W[j * H : (j + 1) * H].T.to(ex.down.dtype))
        rep["changed"] = True
    else:
        rep["changed"] = False
    return rep


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(student, teacher, args, dev):
    agree = n = 0
    ce_s = ce_t = kl = 0.0
    for x in batches(args.eval_data, args.eval_chunks, args.seq_len, max(1, args.batch // 2), dev):
        lt = teacher(x)["logits"].float()[:, :-1]
        ls = student(x)["logits"].float()[:, :-1]
        y = x[:, 1:].reshape(-1)
        V = lt.shape[-1]
        agree += int((lt.argmax(-1) == ls.argmax(-1)).sum())
        n += y.numel()
        lpt, lps = lt.reshape(-1, V).log_softmax(-1), ls.reshape(-1, V).log_softmax(-1)
        ce_t += float(F.nll_loss(lpt, y, reduction="sum"))
        ce_s += float(F.nll_loss(lps, y, reduction="sum"))
        kl += float(F.kl_div(lps, lpt, log_target=True, reduction="sum"))
        del lt, ls, lpt, lps
    return dict(agreement=agree / n, ce_student=ce_s / n, ce_teacher=ce_t / n, kl=kl / n, tokens=n)


def main():
    args = parse()
    assert not os.environ.get("SENTINAL_SPARSITY"), (
        "unset SENTINAL_SPARSITY: the teacher must be exact"
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    teacher = load_checkpoint(args.ckpt, args.device).eval()
    student = load_checkpoint(args.ckpt, args.device).eval()
    for m in (teacher, student):
        m.mtp = None  # not needed here; the saved file keeps it
        for p in m.parameters():
            p.requires_grad_(False)
    student.set_top_k(args.k, rescale=False)  # as gen_lookahead --top-k: kept experts keep 1/8 each
    n_loops, n_core = student.cfg.max_loops, len(student.core.layers)
    own = [own_experts(l.moe, n_loops) for l in student.core.layers]
    print(
        f"{n_core} core layers x {n_loops} loops, own experts per loop {[len(o) for o in own[0]]}, "
        f"hidden per expert {student.core.layers[0].moe.experts.down.shape[-1]}, top-k {args.k}"
    )

    vocab = student.cfg.vocab_size
    args.calib_data, args.eval_data = load_corpus(args.calib, vocab), load_corpus(args.eval, vocab)
    rs, rt = Rec(), Rec()
    instrument(student, rs, own, teacher=False)
    instrument(teacher, rt, own, teacher=True)

    before = evaluate(student, teacher, args, dev)
    print(
        f"before: agreement {before['agreement']:.4f}  CE student {before['ce_student']:.4f}  "
        f"teacher {before['ce_teacher']:.4f}  KL {before['kl']:.4f}  ({before['tokens']:,} eval tokens)"
    )

    units = [(k, i) for k in range(n_loops) for i in range(n_core)][: args.max_units]
    reports, t0 = [], time.time()
    for u, unit in enumerate(units):
        rep = fit_unit(student, teacher, rs, rt, unit, own, args, dev)
        reports.append(rep)
        print(
            f"[{u + 1}/{len(units)}] {rep['unit']}: held-out error {rep['val_rel_err_before']:.4f} -> "
            f"{rep['val_rel_err_after']:.4f}  ridge {rep['ridge']:g}  {'' if rep['changed'] else '(kept old) '}"
            f"{(time.time() - t0) / 60:.1f} min"
        )

    after = evaluate(student, teacher, args, dev)
    print(
        f"after:  agreement {after['agreement']:.4f}  CE student {after['ce_student']:.4f}  "
        f"teacher {after['ce_teacher']:.4f}  KL {after['kl']:.4f}"
    )

    out = Path(args.out)
    shutil.copytree(args.ckpt, out)  # config, tokenizer, Q.pt, ... unchanged
    sd = load_file(out / "model.safetensors")
    for i, layer in enumerate(student.core.layers):
        key = f"core.layers.{i}.moe.experts.down"
        assert key in sd, f"{key} not in the checkpoint"
        sd[key] = layer.moe.experts.down.detach().to(sd[key].dtype).cpu().contiguous()
    save_file(sd, out / "model.safetensors")
    (out / "imitate_log.json").write_text(
        json.dumps(
            dict(
                args={k: v for k, v in vars(args).items() if not k.endswith("_data")},
                before=before,
                after=after,
                units=reports,
            ),
            indent=1,
        )
    )
    print(f"saved {out} (only experts.down changed; run it at --top-k {args.k})")


if __name__ == "__main__":
    main()
