"""Can compressed versions of our model draft for the full model? (no training)

For each variant, on held-out corpus chunks: its own CE, top-1 agreement alpha with the
dense model, expected accepted tokens per check E (from real agreement runs, drafting
--gamma tokens), cost c (fraction of dense weights read per token) and estimated
speculative-decoding speedup E / (gamma*c + 1). Greedy speculative decoding is lossless:
the output is exactly the dense model's.

Variants:
  teal:qkv=0.3,gu=0.3,down=0.3   TEAL thresholds on the dense checkpoint
  topk:4 | topk:2                fewer experts per token (same weights)
  loops:1                        exit after loop 1 (skip loop 2)
  ckpt:/path/to/checkpoint       a separate model (e.g. a smaller width)
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from sentinal.engine.load import load_checkpoint


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--variants", nargs="+", default=[
        "teal:qkv=0.3,gu=0.3,down=0.3", "teal:qkv=0.5,gu=0.5,down=0.5", "teal:qkv=0.3,gu=0.3,down=0.5",
        "topk:4", "topk:2", "loops:1", "ckpt:/data/checkpoints/c0-day0-fim"])
    ap.add_argument("--corpus", default="/data/fit/corpus_v0_student.bin")
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def tokens(args, vocab):
    for dt in (np.uint32, np.uint16):
        data = np.memmap(args.corpus, dtype=dt, mode="r")
        x = np.asarray(data[-args.chunks * args.seq_len:]).astype(np.int64)
        if x.max() < vocab:
            return torch.from_numpy(x).view(args.chunks, args.seq_len)
    raise ValueError("corpus dtype")


def cost(model, n_loops=None, top_k=None, teal=None):
    """Weights read per token (embedding lookup ignored)."""
    teal = teal or {}
    keep = {s: 1 - teal.get(s, 0.0) for s in ("qkv", "gu", "down")}

    def attn(a):
        qkv = sum(getattr(a, n).weight.numel() for n in ("q_proj", "k_proj", "v_proj"))
        return qkv * keep["qkv"] + a.o_proj.weight.numel()

    def ffn(gate_up, down):
        return gate_up * keep["gu"] + down * keep["down"]

    total = 0.0
    for b in list(model.prelude) + list(model.coda):
        m = b.mlp
        total += attn(b.self_attn) + ffn(m.gate_proj.weight.numel() + m.up_proj.weight.numel(),
                                         m.down_proj.weight.numel())
    loops = n_loops or model.cfg.max_loops
    for c in model.core.layers:
        ex = c.moe.experts
        k = top_k or c.moe.top_k
        per_expert = ex.gate[0].numel()
        for l in range(loops):
            total += attn(c.attn_for(l)) + ffn(2 * k * per_expert, k * per_expert)
    return total + model.output_weight().numel()


@torch.no_grad()
def predict(model, ids, device, n_loops=None, batch=2):
    """Top-1 predictions and per-token CE on the real next token."""
    tops, ces = [], []
    for i in range(0, len(ids), batch):
        x = ids[i:i + batch].to(device)
        logits = model(x, n_loops=n_loops)["logits"][:, :-1].float()
        tops.append(logits.argmax(-1).cpu())
        ces.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                   reduction="none").view(x.shape[0], -1).cpu())
    return torch.cat(tops), torch.cat(ces)


def accepted(agree, gamma):
    """Expected tokens per verification: 1 (the verifier's own token) + drafted tokens accepted,
    i.e. the agreement run starting at each position, capped at gamma."""
    a = agree.numpy().astype(np.int32)
    run = np.zeros_like(a)
    for t in range(a.shape[1] - 1, -1, -1):
        nxt = run[:, t + 1] if t + 1 < a.shape[1] else 0
        run[:, t] = a[:, t] * (1 + nxt)
    return 1 + np.minimum(run, gamma).mean()


def load_variant(spec, args):
    kind, _, arg = spec.partition(":")
    if kind == "teal":
        os.environ["SENTINAL_SPARSITY"] = arg
        try:
            m = load_checkpoint(args.dense, args.device).eval()
        finally:
            del os.environ["SENTINAL_SPARSITY"]
        teal = {k: float(v) for k, v in (p.split("=") for p in arg.split(","))}
        return m, None, cost(m, teal=teal)
    if kind == "topk":
        m = load_checkpoint(args.dense, args.device).eval()
        m.set_top_k(int(arg), rescale=False)
        return m, None, cost(m, top_k=int(arg))
    if kind == "loops":
        m = load_checkpoint(args.dense, args.device).eval()
        return m, int(arg), cost(m, n_loops=int(arg))
    if kind == "ckpt":
        m = load_checkpoint(arg, args.device).eval()
        return m, None, cost(m)
    raise ValueError(spec)


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = True
    assert not os.environ.get("SENTINAL_SPARSITY"), "unset SENTINAL_SPARSITY: the dense model must be exact"
    dense = load_checkpoint(args.dense, args.device).eval()
    ids = tokens(args, dense.embed_tokens.num_embeddings)
    d_top, d_ce = predict(dense, ids, args.device)
    d_cost = cost(dense)
    del dense
    torch.cuda.empty_cache()

    g = args.gamma
    print(f"dense: CE {d_ce.mean():.4f} nats/token, {d_cost / 1e6:.0f}M weights read per token\n")
    print(f"{'variant':32} {'CE':>7} {'dCE':>7} | {'alpha':>6} {'E(g=' + str(g) + ')':>7} {'cost':>6} {'speedup':>8}")
    for spec in args.variants:
        m, n_loops, c = load_variant(spec, args)
        top, ce = predict(m, ids, args.device, n_loops=n_loops)
        del m
        torch.cuda.empty_cache()
        agree = top == d_top
        E = accepted(agree, g)
        rel = c / d_cost
        print(f"{spec:32} {ce.mean():7.4f} {ce.mean() - d_ce.mean():+7.4f} | "
              f"{agree.float().mean():6.3f} {E:7.2f} {rel:6.2f} {E / (g * rel + 1):7.2f}x")


if __name__ == "__main__":
    main()
