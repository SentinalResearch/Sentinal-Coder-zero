"""Our DecoderBlock vs every real Qwen2.5-Coder layer (weights copied by name).

hidden_states[i] is layer i's input, hidden_states[i+1] its output.
The final entry is taken after the last norm, so the last layer is skipped.
"""

import os

import pytest
import torch

from sentinal import paths
from sentinal.config import QwenDonorConfig
from sentinal.model.layers import DecoderBlock, RotaryEmbedding

DONOR = paths.donor(os.environ.get("SENTINAL_PARITY_DONOR", "Qwen2.5-Coder-0.5B"))
PROMPT = (
    'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n'
    "    if n < 2:\n        return n\n\n\nclass LRUCache:\n"
)

pytestmark = [
    pytest.mark.skipif(not DONOR.exists(), reason=f"{DONOR} not downloaded"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]


def test_every_layer_matches_qwen():
    from sentinal.donors import load_donor

    cfg = QwenDonorConfig.from_hf(DONOR)
    model, tok = load_donor(DONOR.name, device="cuda:0", dtype=torch.float32)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to("cuda:0")
    with torch.inference_mode():
        hs = model(ids, output_hidden_states=True).hidden_states

    block = DecoderBlock(
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.intermediate_size,
        qkv_bias=True,
        eps=cfg.rms_norm_eps,
    ).to("cuda:0")
    cos, sin = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)(
        torch.arange(ids.shape[1], device="cuda:0"), torch.float32
    )

    worst = 0.0
    for i in range(cfg.num_hidden_layers - 1):
        block.load_state_dict(model.model.layers[i].state_dict())  # strict: names must match
        with torch.inference_mode():
            out = block(hs[i], cos, sin)
        rel = ((out - hs[i + 1]).abs().max() / hs[i + 1].abs().max()).item()
        worst = max(worst, rel)
    print(f"\nworst relative error over {cfg.num_hidden_layers - 1} layers: {worst:.2e}")
    assert worst < 1e-4, worst
