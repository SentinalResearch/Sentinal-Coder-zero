import torch

from sentinal.config import SentinalConfig, load_yaml
from sentinal.engine.cache import KVCache, PassLayout


def c0():
    return load_yaml(SentinalConfig, "configs/sentinal_c0.yaml")


def test_pass_layout_equals_donor_layers():
    cfg, L = c0(), PassLayout(c0())
    assert L.n_passes == 28
    seen = [L.prelude(i) for i in range(cfg.n_prelude)]
    seen += [L.core(j, k) for k in range(cfg.max_loops) for j in range(cfg.n_core)]
    seen += [L.coda(i) for i in range(cfg.n_coda)]
    assert seen == list(range(28)), "execution order must be 0..27"
    assert L.core(0, 0) == 2 and L.core(0, 1) == 14 and L.core(11, 1) == 25  # transplant map
    assert L.name(17) == "core3.L2" and L.name(27) == "coda1"


def test_cache_write_read_advance():
    cache = KVCache(c0(), max_len=16, device="cpu", dtype=torch.float32)
    k1, v1 = torch.randn(1, 2, 3, 128), torch.randn(1, 2, 3, 128)   # prefill 3 tokens
    for p in range(28):
        cache.write(p, k1, v1)
    cache.advance(3)
    k2, v2 = torch.randn(1, 2, 1, 128), torch.randn(1, 2, 1, 128)   # decode 1 token
    cache.write(5, k2, v2)
    k, v = cache.read(5, 1)
    assert k.shape == (1, 2, 4, 128)
    torch.testing.assert_close(k[:, :, :3], k1)
    torch.testing.assert_close(v[:, :, 3:], v2)


def test_cache_size_for_c0():
    cache = KVCache(c0(), max_len=16_384, device="meta")
    assert cache.bytes_per_token == 28 * 2 * 2 * 128 * 2          # 28 KB per token in bf16
    assert cache.nbytes / 2**20 < 500                              # ~448 MiB at 16k
