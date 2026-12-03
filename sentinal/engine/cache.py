"""Static KV cache for the looped model: one slot per pass, allocated once.

Pass layout (execution order) = donor layer numbering for a one-to-one transplant:
    prelude i        -> i
    core j, loop k   -> n_prelude + k * n_core + j
    coda i           -> n_prelude + n_core * max_loops + i
Shape: (n_passes, streams, n_kv_heads, max_len, head_dim). Static so CUDA graphs can capture it.
"""


from __future__ import annotations

import torch

from sentinal.config import SentinalConfig

class PassLayout:
    """Maps (part, layer, loop) to a cache slot. One place, used by engine, trace and viz."""

    def __init__(self, cfg: SentinalConfig, n_loops: int | None = None):
        self.n_prelude, self.n_core, self.n_coda = cfg.n_prelude, cfg.n_core, cfg.n_coda
        self.n_loops = n_loops or cfg.max_loops
        self.n_passes = self.n_prelude + self.n_core * self.n_loops + self.n_coda

    def prelude(self, i: int) -> int:
        return i

    def core(self, j: int, k: int) -> int:
        return self.n_prelude + k * self.n_core + j

    def coda(self, i: int) -> int:
        return self.n_prelude + self.n_core * self.n_loops + i

    def name(self, p: int) -> str:
        """Human-readable pass name for traces: 'prelude0', 'core3.L2', 'coda1'."""
        if p < self.n_prelude:
            return f"prelude{p}"

        p -= self.n_prelude
        if p < self.n_core * self.n_loops: 
            return f"core{p % self.n_core}.L{p // self.n_core + 1}"
        return f"coda{p - self.n_core * self.n_loops}"



class KVCache: 
    def __init__(self, cfg: SentinalConfig, max_len: int, device, dtype = torch.bfloat16, streams: int = 1, n_loops: int | None = None):
        self.layout = PassLayout(cfg, n_loops)
        self.max_len , self.streams = max_len, streams
        shape = (self.layout.n_passes, streams, cfg.n_kv_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.pos = 0   # number of tokens already stored (same for every pass)

    def reset(self) -> None:
        self.pos = 0 # No need to zero memory: reads never go pass pos.

    def write(self, p: int, k: torch.Tensor, v: torch.Tensor) -> None:
            """Store this step's keys/values for pass p at positions [pos, pos + T).
            k, v: (streams, n_kv_heads, T, head_dim), already rotated (RoPE applied)."""
            T = k.shape[2] 
            assert self.pos + T <= self.max_len, f"cache full: {self.pos} + {T} > {self.max_len}"
            self.k[p, :, :, self.pos : self.pos + T] = k
            self.v[p, :, :, self.pos : self.pos + T] = v

    def read(self, p: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
            """All keys/values for pass p up to and including this step's T new tokens."""
            end = self.pos + T
            return self.k[p, :, :, :end], self.v[p, :, :, :end]

    def advance(self, T: int) -> None:
        """Call once per forward, after ALL passes wrote their T tokens."""
        self.pos += T

    @property
    def bytes_per_token(self) -> int:
        n, s, h, _, d = self.k.shape
        return 2 * n * s * h * d * self.k.element_size()

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes
