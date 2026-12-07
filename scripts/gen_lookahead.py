"""Phase 2, step 4c: lookahead-decoding ceiling test.

Does thinking ahead *during generation* help c0w-day0? At each step:
  greedy     take the most likely token
  lookahead  if the model is unsure (top prob < --tau): take the top-k candidates, roll each
             out greedily for --depth tokens (as one batch), keep the first token of the path
             with the highest total log-prob. Confident steps stay greedy.
Writes EvalPlus samples (solution = prompt + completion); score them with the usual Docker
evaluation. Run greedy through this same script as the baseline (same stops, same prompts).
Slow on purpose: no KV cache, the whole sequence is re-run at each step.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import os
from sentinal.engine.load import load_checkpoint

try:  # same stop strings as our EvalPlus runs, if importable (scripts/ is on sys.path)
    from gen_evalplus import STOPS
except Exception:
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


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = load_checkpoint(args.ckpt, args.device).eval()
    model.mtp = None                                   # skip the MTP head: not needed here
    if args.top_k:
        model.set_top_k(args.top_k, rescale = False)
    tok = Tok(args.tokenizer)
    eos = {i for i in (tok.id(n) for n in EOS_NAMES) if i is not None}

    probs = problems(args.dataset)
    tasks = sorted(probs)[args.shard::args.nshards][: args.limit]
    tag = "greedy" if args.mode == "greedy" else f"look_k{args.k}_d{args.depth}_t{args.tau}"
    if args.top_k:
        tag += f"_e{args.top_k}"
    if os.environ.get("SENTINAL_SPARSITY"):
        tag += "_teal" + os.environ["SENTINAL_SPARSITY"].replace("qkv=", "").replace("gu=", "").replace("down=", "").replace(",", "-")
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
            completion = complete(model, tok, prompt, args, eos, stats)
            f.write(json.dumps({"task_id": task, "solution": prompt + completion}) + "\n")
            f.flush()
            s = max(stats["steps"], 1)
            print(f"[{n}/{len(tasks)}] {task}  {time.time() - t0:.0f}s  "
                  f"looked ahead {stats['looked'] / s:.1%} of steps, changed {stats['changed'] / s:.1%}")
    print(f"done: {out}")


if __name__ == "__main__":
    main()
