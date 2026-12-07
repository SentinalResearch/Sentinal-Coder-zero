"""Typed configs for donors, the Sentinal model, and runs.

Rules:
- Unknown keys are errors (catches YAML typos).
- validate() checks shapes that would otherwise fail deep inside the model.
- param_counts() lets us check total/active size before building anything.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass
class QwenDonorConfig:
    """Qwen2.5-Coder architecture, read from its Hugging Face config.json."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    # Qwen2 puts biases on the q/k/v projections (not on o, not in the MLP).
    # This is fixed in the architecture, not stored in config.json.
    qkv_bias: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, path: str | Path) -> QwenDonorConfig:
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"

        raw = json.loads(p.read_text())
        wanted = {f.name for f in fields(cls)} - {"qkv_bias"}
        missing = wanted - raw.keys()

        if missing:
            raise KeyError(f"{p}: missing keys {sorted(missing)}")

        cfg = cls(**{k: raw[k] for k in wanted})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        assert self.hidden_size % self.num_attention_heads == 0, "hidden_size must split into heads"
        assert self.num_attention_heads % self.num_key_value_heads == 0, "GQA groups must be whole"
        assert self.head_dim % 2 == 0, "RoPE needs an even head_dim"


@dataclass
class SentinalConfig:
    """The Sentinal Looped-MoE architecture. Defaults = draft v0 (~500M total / ~120M active)."""

    # vocabulary
    vocab_size: int = 49_152
    d_model: int = 768
    tie_embeddings: bool = True

    # Attention
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64  # NOT forced to d_model / n_heads (Inkling breaks that rule)
    qkv_bias: bool = False
    qk_norm: bool = True
    attn_output_gate: bool = True
    sliding_window: int = 1024  # local layers attend to this many past tokens
    global_every: int = 3  # in the core block, every 3rd layer is global
    coda_last_global: bool = True
    rope_theta: float = 1_00_000.0
    max_seq_len: int = 16_384

    # depth
    n_prelude: int = 2
    n_core: int = 6  # shared layers, run max_loops times
    n_coda: int = 2
    max_loops: int = 2
    min_loops: int = 1  # Training smaples loops in [min_loops, max_loops]

    # feed-foward
    dense_ffn_hidden: int = 2560  # prelude/coda layers
    n_experts: int = 30  # routed experts per core layer
    n_shared_experts: int = 1
    top_k: int = 2
    expert_hidden: int = 1024

    # Sentinal extras
    routing_memory: bool = False  # Experimental (which we will test later)
    loop_lora_rank: int = 0
    attn_per_loop: bool = False
    exit_gate: bool = True
    mtp_heads: int = 1
    rms_eps: float = 1e-6
    plan: bool = False  # Sentinal thinking path (planner + drafter between loop 1 and 2)
    plan_k: int = 3  # branches per position
    plan_mode: str = "branches"  # "branches" = Sentinal, "adapter" = control (never sees branches)

    def validate(self) -> None:
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be a multiple of n_kv_heads"
        assert self.head_dim % 2 == 0, "RoPE needs an even head_dim"
        assert 1 <= self.top_k <= self.n_experts, "top_k must be in [1, n_experts]"
        assert 1 <= self.min_loops <= self.max_loops, "need 1 <= min_loops <= max_loops"
        assert self.n_core >= 1, "core block needs at least one layer"
        assert self.global_every >= 1
        assert self.sliding_window <= self.max_seq_len
        assert self.loop_lora_rank >= 0
        if self.attn_per_loop:
            assert self.loop_lora_rank == 0, "attn_per_loop, replaces LoRA: set loop_lora_rank=0"
            assert self.max_loops >= 2, "attn_per_loop needs max_loops >= 2"
        assert self.plan_mode in ("branches", "adapter")

    # -- size accounting (check before building; numbers go in the paper) --
    def _attn_params(self) -> int:
        q = self.d_model * self.n_heads * self.head_dim
        kv = 2 * self.d_model * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * self.d_model
        bias = (self.n_heads + 2 * self.n_kv_heads) * self.head_dim if self.qkv_bias else 0
        gate = self.d_model * self.n_heads if self.attn_output_gate else 0  # one gate per head
        qkn = 2 * self.head_dim if self.qk_norm else 0
        return q + kv + o + bias + gate + qkn + 2 * self.d_model  # + 2 RMSNorms

    def _lora_parms(self) -> int:
        """Per-loop LoRA on q/k/v/o of each core layer (+ q/k/v bias deltas)."""
        if self.loop_lora_rank == 0:
            return 0

        r, d = self.loop_lora_rank, self.d_model
        q, kv = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        per_loop = r * (d + q) + 2 * r * (d + kv) + r * (q + d)

        if self.qkv_bias:
            per_loop += q + 2 * kv

        return self.max_loops * per_loop

    def param_counts(self) -> dict[str, int]:
        swiglu = lambda hidden: 3 * self.d_model * hidden  # gate, up, down
        emb = self.vocab_size * self.d_model * (1 if self.tie_embeddings else 2)
        attn = self._attn_params()
        dense_layer = attn + swiglu(self.dense_ffn_hidden)

        expert = swiglu(self.expert_hidden)
        router = self.d_model * self.n_experts + self.max_loops * self.n_experts  # + per-loop bias
        if self.routing_memory:
            router += self.n_experts**2 + 1
        n_attn = self.max_loops if self.attn_per_loop else 1
        norms = 2 * self.d_model  # input + post-attention RMSNorm: per layer, not per loop
        core_common = n_attn * (attn - norms) + norms + self._lora_parms() + router
        core_total = core_common + (self.n_experts + self.n_shared_experts) * expert
        core_active = core_common + (self.top_k + self.n_shared_experts) * expert

        n_dense = self.n_prelude + self.n_coda
        body_total = n_dense * dense_layer + self.n_core * core_total
        boday_active = n_dense * dense_layer + self.n_core * core_active

        return {
            "total": emb + body_total + self.d_model,
            "active": emb + boday_active + self.d_model,
            "active_non_embedding": boday_active,
            # params touched per token at max loops (compute, not storage):
            "compute_per_token": n_dense * dense_layer + self.max_loops * self.n_core * core_active,
        }


# -------------- runs
@dataclass
class RunConfig:
    name: str
    seed: int = 1234
    output_dir: str = "runs"
    wandb_project: str = "sentinal-coder"
    wandb_mode: str = "online"  # online | offline | disabled


# -------------- YAML Helpers
def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    obj = cls(**data)
    if hasattr(obj, "validate"):
        obj.validate()
    return obj


def load_yaml(cls: type[T], path: str | Path, overrides: list[str] | None = None) -> T:
    """Load a config, then apply CLI overrides like ['max_loops=3', 'routing_memory=true']."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, value = item.partition("=")
        data[key.strip()] = yaml.safe_load(value)  # "3" -> 3, "true" -> True
    return from_dict(cls, data)


def save_yaml(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(asdict(obj), sort_keys=False))
