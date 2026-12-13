"""Phase 2, step 4c: lookahead-decoding ceiling test.

Does thinking ahead *during generation* help c0w-day0? At each step:
  greedy     take the most likely token
  lookahead  if the model is unsure (top prob < --tau): take the top-k candidates, roll each
             out greedily for --depth tokens (as one batch), keep the first token of the path
             with the highest total log-prob. Confident steps stay greedy.
Writes EvalPlus samples (solution = prompt + completion); score them with the usual Docker
evaluation. Run greedy through this same script as the baseline (same stops, same prompts).
Engines (--engine):
  legacy  (default) plain model.forward, no KV cache, the whole sequence re-run at each step.
          The reference: slow, but it is the model exactly as we fit it. Needed for lookahead.
  graph   greedy only: KV cache + CUDA graph + Triton kernels (MoE, norm+qkv, flash-decoding),
          and the sparse TEAL kernels when SENTINAL_SPARSITY is set. Same model, ~10-50x faster.
          Falls back to legacy (with a message) if the engine cannot run this checkpoint.
          Its numerics differ from legacy at bf16 noise level, so scores can move by a point or
          two: compare engine runs only with engine runs (files are tagged _eng).
"""
import argparse
import json
import time
from pathlib import Path

import torch
import os
from sentinal.engine.load import load_checkpoint

# (this used to try `from gen_evalplus import STOPS`, which never existed -> always this tuple)
STOPS = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\nassert")
EOS_NAMES = ("<|endoftext|>", "<|im_end|>", "<|file_sep|>", "<|fim_pad|>")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/checkpoints/c0w-day0")
    ap.add_argument("--tokenizer", required=True, help="same tokenizer path gen_evalplus.py uses")
    ap.add_argument("--dataset", default="humaneval", choices=["humaneval", "mbpp"])
    ap.add_argument("--mode", default="lookahead", choices=["greedy", "lookahead"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.8, help="look ahead only if top prob < tau (1.0 = always)")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (smoke test)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default="/data/evalplus/lookahead")
    ap.add_argument("--top-k", type=int, default=None, help="experts per token, helper included")
    ap.add_argument("--engine", default="legacy", choices=["legacy", "graph"],
                    help="graph = fast KV-cache engine for greedy (see docstring)")
    ap.add_argument("--verify", type=int, default=32,
                    help="graph engine: tokens to cross-check against legacy on the first task (0=off)")

    return ap.parse_args()


class Tok:
    """Works with a tokenizer.json file or a Hugging Face tokenizer folder."""

    def __init__(self, path):
        self.hf = not path.endswith(".json")
        if self.hf:
            from transformers import AutoTokenizer
            self.t = AutoTokenizer.from_pretrained(path)
        else:
            from tokenizers import Tokenizer
            self.t = Tokenizer.from_file(path)

    def encode(self, s):
        return self.t.encode(s, add_special_tokens=False) if self.hf else self.t.encode(s, add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=True)

    def id(self, s):
        i = self.t.convert_tokens_to_ids(s) if self.hf else self.t.token_to_id(s)
        return None if i is None or (self.hf and i == self.t.unk_token_id) else i


def problems(name):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    return get_human_eval_plus() if name == "humaneval" else get_mbpp_plus()


@torch.no_grad()
def next_lp(model, ids):
    """(B, L) token ids -> (B, V) log-probs of the next token."""
    return model(ids)["logits"][:, -1].float().log_softmax(-1)


@torch.no_grad()
def choose(model, ids, args, stats):
    lp = next_lp(model, ids)[0]
    top_lp, top = lp.topk(args.k)
    if args.mode == "greedy" or top_lp[0].exp().item() >= args.tau:
        return top[0].item()
    stats["looked"] += 1
    branch = torch.cat([ids.expand(args.k, -1), top[:, None]], 1)     # k candidate paths
    score = top_lp.clone()
    for _ in range(args.depth):                                       # greedy rollout, batched
        nlp = next_lp(model, branch)
        best_lp, best = nlp.max(-1)
        score += best_lp
        branch = torch.cat([branch, best[:, None]], 1)
    pick = score.argmax().item()
    stats["changed"] += pick != 0
    return top[pick].item()


def cut(text):
    """Truncate at the earliest stop string."""
    ends = [i for i in (text.find(s) for s in STOPS) if i >= 0]
    return text[:min(ends)] if ends else text


def complete(model, tok, prompt, args, eos, stats):
    ids = torch.tensor([tok.encode(prompt)], device=args.device)
    out = []
    for _ in range(args.max_new):
        t = choose(model, ids, args, stats)
        stats["steps"] += 1
        if t in eos:
            break
        out.append(t)
        ids = torch.cat([ids, torch.tensor([[t]], device=args.device)], 1)
        text = tok.decode(out)
        if cut(text) != text:
            return cut(text)
    return cut(tok.decode(out))


def build_engine(model, max_len, args):
    """GraphEngine, warmed up: compiles the Triton kernels and records the CUDA graph."""
    from sentinal.engine.graph import GraphEngine

    eng = GraphEngine(model, max_len, triton_moe=True)
    warm = torch.randint(0, model.cfg.vocab_size, (1, 8), device=args.device)
    eng.reset()
    eng.forward(warm)
    eng.forward(warm[:, :1])  # first one-token step records the graph
    eng.reset()
    return eng


@torch.no_grad()
def complete_engine(engine, tok, prompt, args, eos, stats):
    """Greedy completion through the KV-cache engine. Same stops and truncation as complete()."""
    engine.reset()
    ids = torch.tensor([tok.encode(prompt)], device=args.device)
    logits = engine.forward(ids)[0, -1]  # prefill
    out = []
    for _ in range(args.max_new):
        t = int(logits.argmax())
        stats["steps"] += 1
        if t in eos:
            break
        out.append(t)
        if len(out) % 4 == 0:  # decoding every token is wasted work; cut() fixes any overshoot
            text = tok.decode(out)
            if cut(text) != text:
                return cut(text)
        logits = engine.forward(torch.tensor([[t]], device=args.device))[0, -1]
    return cut(tok.decode(out))


@torch.no_grad()
def verify_engine(model, engine, tok, prompt, args, n):
    """Greedy tokens of the engine vs the legacy forward on one prompt (bf16 may diverge late)."""
    ids = torch.tensor([tok.encode(prompt)], device=args.device)
    engine.reset()
    logits = engine.forward(ids)[0, -1]
    got = []
    for _ in range(n):
        got.append(int(logits.argmax()))
        logits = engine.forward(torch.tensor([[got[-1]]], device=args.device))[0, -1]
    ref, cur = [], ids
    for _ in range(n):
        ref.append(int(next_lp(model, cur)[0].argmax()))
        cur = torch.cat([cur, torch.tensor([[ref[-1]]], device=args.device)], 1)
    same = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), n)
    print(f"[verify] engine == legacy for the first {same}/{n} greedy tokens")
    engine.reset()
    return same


def main():
    args = parse()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))  # Triton + CUDA graphs use the CURRENT device
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_checkpoint(args.ckpt, args.device).eval()
    model.mtp = None                                   # skip the MTP head: not needed here
    if args.top_k:
        model.set_top_k(args.top_k, rescale = False)
    tok = Tok(args.tokenizer)
    eos = {i for i in (tok.id(n) for n in EOS_NAMES) if i is not None}

    probs = problems(args.dataset)
    tasks = sorted(probs)[args.shard::args.nshards][: args.limit]

    engine = None
    if args.engine == "graph":
        if args.mode != "greedy":
            print("[engine] lookahead needs branching: using legacy")
        else:
            try:
                longest = max(len(tok.encode(probs[t]["prompt"])) for t in tasks)
                engine = build_engine(model, longest + args.max_new + 8, args)
                if args.verify:
                    verify_engine(model, engine, tok, probs[tasks[0]]["prompt"], args, args.verify)
                print(f"[engine] graph ({engine.teal or 'dense'} TEAL kernels), max_len {engine.cache.max_len}")
            except Exception as e:  # engine can't run this checkpoint: keep the run going, slowly
                print(f"[engine] graph unavailable ({type(e).__name__}: {e}); using legacy")
                engine = None
    tag = "greedy" if args.mode == "greedy" else f"look_k{args.k}_d{args.depth}_t{args.tau}"
    if args.top_k:
        tag += f"_e{args.top_k}"
    if os.environ.get("SENTINAL_SPARSITY"):
        tag += "_teal" + os.environ["SENTINAL_SPARSITY"].replace("qkv=", "").replace("gu=", "").replace("down=", "").replace(",", "-")
    if engine is not None:
        tag += "_eng"  # never mix engine and legacy samples in one file (resume + comparisons)
    out = Path(args.out_dir) / f"{args.dataset}_{Path(args.ckpt).name}_{tag}_s{args.shard}of{args.nshards}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["task_id"] for l in out.open()} if out.exists() else set()
    print(f"{len(tasks)} tasks ({len(done)} already done) -> {out}\nstops: {STOPS}  eos ids: {sorted(eos)}")

    stats = dict(steps=0, looked=0, changed=0)
    t0 = time.time()
    with out.open("a") as f:
        for n, task in enumerate(tasks, 1):
            if task in done:
                continue
            prompt = probs[task]["prompt"]
            if engine is not None:
                completion = complete_engine(engine, tok, prompt, args, eos, stats)
            else:
                completion = complete(model, tok, prompt, args, eos, stats)
            f.write(json.dumps({"task_id": task, "solution": prompt + completion}) + "\n")
            f.flush()
            s = max(stats["steps"], 1)
            print(f"[{n}/{len(tasks)}] {task}  {time.time() - t0:.0f}s  "
                  f"looked ahead {stats['looked'] / s:.1%} of steps, changed {stats['changed'] / s:.1%}")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
