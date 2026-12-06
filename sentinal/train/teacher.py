"""Teacher for KD: Qwen reads the student's tokens (mapped to its own ids) and predicts over
the student's 49,152-token vocabulary only (its LM head restricted to the kept rows)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from sentinal.donors import load_donor


class Teacher:
    def __init__(self, donor: str, kept: torch.Tensor, device, shard: bool = False):
        self.model, _ = load_donor(donor, device=str(device), dtype=torch.bfloat16)
        self.model.eval().requires_grad_(False)
        self.kept = kept.to(device)
        head = self.model.lm_head.weight
        self.head = head[self.kept].contiguous()  # (49152, 1536), kept whole
        self.model.lm_head = torch.nn.Identity()
        if shard:  # each GPU keeps half the layers'
            from torch.distributed.fsdp import fully_shard  # weights; gathered layer by

            for layer in self.model.model.layers:  # layer during its forward
                fully_shard(layer)
            fully_shard(self.model.model)
        torch.cuda.empty_cache()

    @torch.no_grad()
    def logits(self, student_ids: torch.Tensor) -> torch.Tensor:
        """student_ids (B, T) in our vocab -> teacher logits (B, T, 49152), bf16."""
        h = self.model.model(input_ids=self.kept[student_ids]).last_hidden_state  # final-normed
        return F.linear(h, self.head)
