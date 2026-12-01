"""Donor and teacher models, loaded through Hugging Face transformers.

We don't re-implement donors: transformers runs them for calibration, teacher logits and evals.
Inkling 2 Mini gets its own loader at M6.
"""

from __future__ import annotations

import torch

from sentinal import paths

FIM = {"qwen": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")}
STOP = {"qwen": ("<|endoftext|>", "<|fim_pad|>", "<|file_sep|>")}


def load_donor(name: str, device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
    """Return (model, tokenizer) for a donor downloaded to /data/donors/<name>."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = paths.donor(name)
    tok = AutoTokenizer.from_pretrained(path)
    model = (
        AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
        .to(device)
        .eval()
    )
    return model, tok


def fim_prompt(prefix: str, suffix: str, family: str = "qwen") -> str:
    p, s, m = FIM[family]
    return f"{p}{prefix}{s}{suffix}{m}"


def stop_ids(tok, family: str = "qwen") -> list[int]:
    ids = [tok.convert_tokens_to_ids(t) for t in STOP[family]]
    return [i for i in ids if i is not None and i != tok.unk_token_id]
