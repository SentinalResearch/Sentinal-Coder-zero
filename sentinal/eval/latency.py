"""Latency on one GPU: time to first token and decode speed (tokens/s), batch size 1."""

from __future__ import annotations

import statistics
import time

import torch

PROMPT = (
    "import os\nimport json\n\n\ndef load_config(path: str) -> dict:\n"
    '    """Load a JSON config file and return it as a dict."""\n'
)


def _timed_generate(model, ids, n: int) -> float:
    torch.cuda.synchronize(model.device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        model.generate(
            ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=ids[0, 0].item()
        )
    torch.cuda.synchronize(model.device)
    return time.perf_counter() - t0


def measure_latency(completer, new_tokens: int = 64, repeats: int = 5) -> dict:
    model, tok = completer.model, completer.tok
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(model.device)
    _timed_generate(model, ids, 8)  # warm-up
    ttft = statistics.median(_timed_generate(model, ids, 1) for _ in range(repeats))
    full = statistics.median(_timed_generate(model, ids, new_tokens) for _ in range(repeats))
    return {
        "ttft_ms": round(ttft * 1000, 1),
        "decode_tok_s": round((new_tokens - 1) / (full - ttft), 1),
        "prompt_tokens": ids.shape[1],
    }
