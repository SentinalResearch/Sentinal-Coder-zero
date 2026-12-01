"""Run the donor over Python calibration text and record what the transplant needs.

Per donor layer l (sums in float64, so they can be normalized later):
  cov_in[l]   sum of x x^T for the residual entering the layer   (input_layernorm input)
  cov_mid[l]  sum of x x^T for the residual after attention       (post_attention_layernorm input)
  act_abs[l]  sum of |a| per FFN neuron, a = silu(gate(u)) * up(u) (down_proj input)
  mid_samples / act_samples: random token rows of the mid residual and of a (float16)
Plus cov_final (input to the final norm) and the number of tokens seen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tqdm import tqdm


@dataclass
class CalibStats:
    n_tokens: int
    cov_in: torch.Tensor  # (L, d, d) float64
    cov_mid: torch.Tensor  # (L, d, d) float64
    cov_final: torch.Tensor  # (d, d)    float64
    act_abs: torch.Tensor  # (L, ffn)  float64
    mid_samples: torch.Tensor  # (L, S, d) float16
    act_samples: torch.Tensor  # (L, S, ffn) float16

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(asdict(self), path)

    @classmethod
    def load(cls, path: Path) -> CalibStats:
        return cls(**torch.load(path, weights_only=True))


def make_chunks(tok, texts: list[str], seq_len: int = 1024, max_seqs: int = 256) -> torch.Tensor:
    """Concatenate texts (separated by end-of-text) and cut into (n_seq, seq_len) token blocks."""
    ids: list[int] = []
    for t in texts:
        ids.extend(tok(t, add_special_tokens=False).input_ids)
        ids.append(tok.eos_token_id)
        if len(ids) >= seq_len * max_seqs:
            break
    n_seq = min(max_seqs, len(ids) // seq_len)
    return torch.tensor(ids[: n_seq * seq_len]).view(n_seq, seq_len)


@torch.inference_mode()
def collect(model, chunks: torch.Tensor, n_samples: int = 4096, seed: int = 0) -> CalibStats:
    dev = next(model.parameters()).device
    layers = model.model.layers
    L, d, F = len(layers), model.config.hidden_size, model.config.intermediate_size
    n_seq, seq_len = chunks.shape
    per_seq = max(1, n_samples // n_seq)

    cov_in = torch.zeros(L, d, d, dtype=torch.float64, device=dev)
    cov_mid = torch.zeros(L, d, d, dtype=torch.float64, device=dev)
    cov_final = torch.zeros(d, d, dtype=torch.float64, device=dev)
    act_abs = torch.zeros(L, F, dtype=torch.float64, device=dev)
    mid_s = torch.zeros(L, n_seq * per_seq, d, dtype=torch.float16)
    act_s = torch.zeros(L, n_seq * per_seq, F, dtype=torch.float16)
    state = {"pos": None, "row": 0}
    gen = torch.Generator().manual_seed(seed)

    def gram(x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, x.shape[-1]).float()
        return (x.T @ x).double()  # fp32 matmul, fp64 accumulation

    # NOTE: forward pre-hooks must return None (a returned value would replace the module input)
    def hook_in(l):
        def fn(module, args):
            cov_in[l] += gram(args[0])

        return fn

    def hook_mid(l):
        def fn(module, args):
            x = args[0]
            cov_mid[l] += gram(x)
            r = state["row"]
            mid_s[l, r : r + per_seq] = x[0, state["pos"]].half().cpu()

        return fn

    def hook_act(l):
        def fn(module, args):
            a = args[0]
            act_abs[l] += a.reshape(-1, F).float().abs().sum(0).double()
            r = state["row"]
            act_s[l, r : r + per_seq] = a[0, state["pos"]].half().cpu()

        return fn

    def hook_final(module, args):
        cov_final.add_(gram(args[0]))

    hooks = [model.model.norm.register_forward_pre_hook(hook_final)]
    for l, layer in enumerate(layers):
        hooks.append(layer.input_layernorm.register_forward_pre_hook(hook_in(l)))
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(hook_mid(l)))
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(hook_act(l)))
    try:
        for s in tqdm(range(n_seq), desc="calibrating"):
            state["pos"] = torch.randperm(seq_len, generator=gen)[:per_seq].to(dev)
            model.model(chunks[s : s + 1].to(dev))  # backbone only: no LM head needed
            state["row"] += per_seq
    finally:
        for h in hooks:
            h.remove()

    return CalibStats(
        n_seq * seq_len, cov_in.cpu(), cov_mid.cpu(), cov_final.cpu(), act_abs.cpu(), mid_s, act_s
    )
