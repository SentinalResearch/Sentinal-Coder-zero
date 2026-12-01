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
