"""One interface for every model we evaluate: donors through transformers now, Sentinal later.

A Completer turns a list of prompts into a list of completions (text after the prompt), greedy.
"""

from __future__ import annotations

from typing import Protocol

import torch


class Completer(Protocol):
    name: str

    def complete(self, prompts: list[str], max_new_tokens: int = 64) -> list[str]: ...


class HFCompleter:
    """Greedy, batched completion for a Hugging Face model (donors, teachers)."""

    def __init__(
        self,
        donor: str,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        batch_size: int = 16,
        family: str = "qwen",
    ):
        from sentinal.donors import load_donor, stop_ids

        self.name = donor
        self.model, self.tok = load_donor(donor, device=device, dtype=dtype)
        self.tok.padding_side = "left"  # left-pad so every prompt ends at the same position
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.stops = stop_ids(self.tok, family)
        self.batch_size = batch_size

    @torch.inference_mode()
    def complete(self, prompts: list[str], max_new_tokens: int = 64) -> list[str]:
        outs: list[str] = []
        for i in range(0, len(prompts), self.batch_size):
            batch = self.tok(
                prompts[i : i + self.batch_size], return_tensors="pt", padding=True
            ).to(self.model.device)
            gen = self.model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.stops,
                pad_token_id=self.tok.pad_token_id,
            )
            new = gen[:, batch["input_ids"].shape[1] :]
            outs.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        return outs

    def unload(self) -> None:
        del self.model
        torch.cuda.empty_cache()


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
        max_len: int = 2048,
        stop_on_newline: bool = False,
        stop_strings: tuple[str, ...] = (),
        fast: bool = False,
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
        if fast:
            from sentinal.engine.graph import GraphEngine

            self.engine = GraphEngine(self.model, max_len=max_len, triton_moe=True)
        else:
            self.engine = ReferenceEngine(self.model, max_len=max_len)
        self.max_len = max_len
        stops = set(special_ids(self.tok, STOP_TOKENS))
        if stop_on_newline:
            stops |= {i for i in range(self.tok.get_vocab_size()) if "\n" in self.tok.decode([i])}
        self.stops = stops
        self.stop_strings = tuple(stop_strings)

    def _until(self):
        if not self.stop_strings:
            return None

        def check(out: list[int]) -> bool:
            if len(out) % 4:  # decoding every token is wasteful
                return False
            text = self.tok.decode(out, skip_special_tokens=True)
            return any(s in text for s in self.stop_strings)

        return check

    @torch.inference_mode()
    def complete(self, prompts: list[str], max_new_tokens: int = 64) -> list[str]:
        from tqdm import tqdm

        from sentinal.engine.sampling import GenConfig, generate

        gc = GenConfig(max_new_tokens=max_new_tokens, stop_ids=self.stops)
        outs = []
        for p in tqdm(prompts, desc=self.name):
            ids = self.tok.encode(p).ids
            assert len(ids) + max_new_tokens <= self.max_len, f"prompt too long ({len(ids)} tokens)"
            r = generate(self.engine, ids, gc, until=self._until())
            outs.append(self.tok.decode(r["tokens"], skip_special_tokens=True))
        return outs

    def unload(self) -> None:
        del self.engine, self.model
        torch.cuda.empty_cache()
