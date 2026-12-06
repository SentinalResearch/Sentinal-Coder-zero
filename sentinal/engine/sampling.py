"""Token selection and the generate() loop, with timing for TTFT and decode speed."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
from tokenizers import Tokenizer

STOP_TOKENS = ("<|endoftext|>", "<|file_sep|>", "<|fim_pad|>", "<|im_end|>")
FIM = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")


def special_ids(tok: Tokenizer, names) -> list[int]:
    ids = [tok.token_to_id(n) for n in names]
    return [i for i in ids if i is not None]


def fim_prompt(tok: Tokenizer, prefix: str, suffix: str) -> list[int]:
    p, s, m = (tok.token_to_id(n) for n in FIM)
    assert None not in (p, s, m), "FIM tokens missing from the trimmed vocab"
    return [p] + tok.encode(prefix).ids + [s] + tok.encode(suffix).ids + [m]


@dataclass
class GenConfig:
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    stop_ids: list[int] = field(default_factory=list)
    seed: int = 0


def pick(logits: torch.Tensor, gc: GenConfig, gen: torch.Generator | None) -> int:
    """logits: (V, ) for the last position."""
    if gc.temperature <= 0:
        return int(logits.argmax())

    probs = torch.softmax(logits.float() / gc.temperature, -1)
    if gc.top_p < 1.0:
        sorted_p, order = probs.sort(descending=True)
        keep = sorted_p.cumsum(-1) - sorted_p < gc.top_p  # Smallest set reaching
        probs = torch.zeros_like(probs).scatter(0, order[keep], sorted_p[keep])
        probs /= probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen))


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def generate(engine, prompt_ids: list[int], gc: GenConfig, until=None) -> dict:
    """until: optional function(list of generated ids) -> True to stop (e.g. a stop string appeared)."""
    device = engine.cache.k.device
    gen = torch.Generator(device=device).manual_seed(gc.seed) if gc.temperature > 0 else None
    engine.reset()
    ids = torch.tensor([prompt_ids], device=device)

    _sync(device)
    t0 = time.perf_counter()
    logits = engine.forward(ids)[0, -1]
    nxt = pick(logits, gc, gen)
    _sync(device)
    t_first = time.perf_counter()

    out = [nxt]
    while len(out) < gc.max_new_tokens and nxt not in gc.stop_ids:
        if until is not None and until(out):
            break
        logits = engine.forward(torch.tensor([[nxt]], device=device))[0, -1]
        nxt = pick(logits, gc, gen)
        out.append(nxt)
    _sync(device)
    t_end = time.perf_counter()

    n_decode = len(out) - 1

    return {
        "tokens": out,
        "prompt_tokens": len(prompt_ids),
        "ttft_ms": round(1000 * (t_first - t0), 1),
        "decode_tok_s": round(n_decode / (t_end - t_first), 1) if n_decode else None,
        "stopped": nxt in gc.stop_ids,
    }


class EngineCompleter:
    """Greedy completion for a Sentinal checkpoint through our reference engine. Batch 1.

    stop_on_newline: stop at the first token containing a newline. The single-line FIM metric
    only looks at the first line, so results are identical but much faster.
    """

    def __init__(
        self,
        ckpt: str,
        tokenizer_path: str,
        device: str = "cuda:0",
        max_len: int = 4096,
        stop_on_newline: bool = False,
        name: str | None = None,
    ):
        from pathlib import Path

        from tokenizers import Tokenizer

        from sentinal.engine.load import load_checkpoint
        from sentinal.engine.reference import ReferenceEngine
        from sentinal.engine.sampling import STOP_TOKENS, special_ids

        self.name = name or Path(ckpt).name
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        assert len(self.tok.encode("<|fim_prefix|>").ids) == 1, "FIM token strings not recognized"
        self.model = load_checkpoint(ckpt, device)
        self.engine = ReferenceEngine(self.model, max_len=max_len)
        stops = set(special_ids(self.tok, STOP_TOKENS))
        if stop_on_newline:
            stops |= {i for i in range(self.tok.get_vocab_size()) if "\n" in self.tok.decode([i])}
        self.stops = stops

    @torch.inference_mode()
    def complete(self, prompts: list[str], max_new_tokens: int = 64) -> list[str]:
        from tqdm import tqdm

        from sentinal.engine.sampling import GenConfig, generate

        gc = GenConfig(max_new_tokens=max_new_tokens, stops_ids=self.stops)
        outs = []
        for p in tqdm(prompts, desc=self.name):
            r = generate(self.engine, self.tok.encode(p).ids, gc)
            outs.append(self.tok.decode(r["tokens"], skip_special_tokens=True))
        return outs

    def unload(self) -> None:
        del self.engine, self.model
        torch.cuda.empty_cache()
