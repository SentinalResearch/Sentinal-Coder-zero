"""Engine on the real Coder-0 checkpoint: bf16 parity vs model.forward, Flash check, then generate.

python scripts/engine_check.py --ckpt /data/checkpoints/c0-day0
"""

import argparse

import torch
from tokenizers import Tokenizer
from torch.nn.attention import SDPBackend, sdpa_kernel

from sentinal import paths
from sentinal.engine.load import load_checkpoint
from sentinal.engine.reference import ReferenceEngine
from sentinal.engine.sampling import STOP_TOKENS, GenConfig, fim_prompt, generate, special_ids
from sentinal.transplant.inputs import load_inputs

PROMPTS = [
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "import numpy as np\n\n\ndef normalize(v):\n",
    "class Stack:\n    def __init__(self):\n",
]
FIM_CASE = ("def mean(xs):\n    ", "\n    return total / len(xs)\n")


def parity(model, tok, text: str, n_prompt: int, n_decode: int, device):
    ids = torch.tensor([tok.encode(text).ids[: n_prompt + n_decode]], device=device)
    with torch.inference_mode():
        ref = model(ids, n_loops=model.cfg.max_loops)["logits"][0].float()
    eng = ReferenceEngine(model, max_len=ids.shape[1] + 8)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):  # errors if Flash can't run
        parts = [eng.forward(ids[:, :n_prompt])]
        parts += [eng.forward(ids[:, t : t + 1]) for t in range(n_prompt, ids.shape[1])]
    got = torch.cat(parts, 1)[0].float()
    agree = (got.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(
        f"parity on {ids.shape[1]} tokens ({n_prompt} prefill + {ids.shape[1] - n_prompt} decode):"
        f" max |dlogit| {(got - ref).abs().max().item():.3f}, top-1 agreement {100 * agree:.2f}%"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(paths.CHECKPOINTS / "c0-day0-fim"))
    ap.add_argument("--donor", default="Qwen2.5-Coder-1.5B")
    ap.add_argument("--max-new", type=int, default=96)

    args = ap.parse_args()
    device = torch.device("cuda:0")

    model = load_checkpoint(args.ckpt, str(device))
    vocab_dir = paths.TRANSPLANT / f"{args.donor}-vocab{model.cfg.vocab_size}"
    tok = Tokenizer.from_file(str(vocab_dir / "tokenizer.json"))
    print(f"loaded {args.ckpt}: {model.num_params(exclude_extras=True) / 1e9:.3f}B params, bf16")

    held_out = load_inputs(
        args.donor, model.cfg.vocab_size, eval_files=30, load_weights=False
    ).held_out
    long_text = max(held_out, key=len)
    parity(model, tok, long_text, n_prompt=1024, n_decode=64, device=device)

    eng = ReferenceEngine(model, max_len=4096)
    gc = GenConfig(max_new_tokens=args.max_new, stop_ids=special_ids(tok, STOP_TOKENS))
    for p in PROMPTS:
        r = generate(eng, tok.encode(p).ids, gc)
        print("=" * 80, f"\n{p}\033[92m{tok.decode(r['tokens'], skip_special_tokens=False)}\033[0m")
        print(
            f"[TTFT {r['ttft_ms']} ms | decode {r['decode_tok_s']} tok/s | {len(r['tokens'])} tokens]"
        )

    prefix, suffix = FIM_CASE
    r = generate(
        eng, fim_prompt(tok, prefix, suffix), GenConfig(max_new_tokens=32, stop_ids=gc.stop_ids)
    )
    print("=" * 80, f"\nFIM: {prefix}\033[92m{tok.decode(r['tokens'])}\033[0m{suffix}")


if __name__ == "__main__":
    main()
