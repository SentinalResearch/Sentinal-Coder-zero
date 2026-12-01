"""Bits per byte: language-modelling quality that is comparable across different tokenizers.

bpb = total negative log-likelihood (in bits) / number of UTF-8 bytes predicted. Lower is better.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _accumulate(logits: torch.Tensor, ids: list[int], decoded_tail: str) -> tuple[float, int]:
    x = torch.tensor(ids, device=logits.device)
    nll = F.cross_entropy(logits[0, :-1].float(), x[1:], reduction="sum").item()
    return nll, len(decoded_tail.encode("utf-8"))


@torch.inference_mode()
def bpb_hf(model, tok, texts: list[str], max_chars: int = 3000, seq_len: int = 1024) -> float:
    nll, nbytes = 0.0, 0
    for t in texts:
        ids = tok(t[:max_chars], add_special_tokens=False).input_ids[:seq_len]
        if len(ids) < 2:
            continue
        logits = model(torch.tensor([ids], device=model.device)).logits
        a, b = _accumulate(logits, ids, tok.decode(ids[1:]))
        nll, nbytes = nll + a, nbytes + b
    return nll / math.log(2) / nbytes


@torch.inference_mode()
def bpb_sentinal(
    model, tok, texts: list[str], n_loops: int, max_chars: int = 3000, seq_len: int = 1024
) -> float:
    dev = next(model.parameters()).device
    nll, nbytes = 0.0, 0
    for t in texts:
        ids = tok.encode(t[:max_chars], add_special_tokens=False).ids[:seq_len]
        if len(ids) < 2:
            continue
        logits = model(torch.tensor([ids], device=dev), n_loops=n_loops)["logits"]
        a, b = _accumulate(logits, ids, tok.decode(ids[1:], skip_special_tokens=False))
        nll, nbytes = nll + a, nbytes + b
    return nll / math.log(2) / nbytes
