"""Sentinal model tests on the tiny config (CPU, ~1 minute)."""

import torch

from sentinal.config import SentinalConfig, load_yaml
from sentinal.model.sentinal import SentinalModel, lm_losses

TINY = "configs/sentinal_tiny.yaml"


def make(overrides=None, seed=0):
    torch.manual_seed(seed)
    cfg = load_yaml(SentinalConfig, TINY, overrides)
    return cfg, SentinalModel(cfg)


def batch(cfg, B=2, T=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab_size, (B, T), generator=g)


def test_shapes():
    cfg, model = make()
    ids = batch(cfg)
    out = model(ids)
    assert out["logits"].shape == (2, 32, cfg.vocab_size)
    assert out["mtp_logits"].shape == (2, 31, cfg.vocab_size)
    assert len(out["gate_logits"]) == cfg.max_loops and out["gate_logits"][0].shape == (2, 32)


def test_param_count_matches_config_exactly():
    for overrides in ([], ["routing_memory=true"]):
        cfg, model = make(overrides)
        assert model.num_params(exclude_extras=True) == cfg.param_counts()["total"]


def test_causal():
    cfg, model = make()
    ids = batch(cfg)
    ids2 = ids.clone()
    ids2[:, -1] = (ids2[:, -1] + 1) % cfg.vocab_size  # change only the last token
    a, b = model(ids, n_loops=2)["logits"], model(ids2, n_loops=2)["logits"]
    torch.testing.assert_close(a[:, :-1], b[:, :-1])


def test_loop_count_changes_output():
    cfg, model = make()
    ids = batch(cfg)
    one, two = model(ids, n_loops=1)["logits"], model(ids, n_loops=2)["logits"]
    assert not torch.allclose(one, two)


def test_routing_memory_starts_as_identity():
    _, plain = make(seed=0)
    _, mem = make(["routing_memory=true"], seed=5)
    missing, unexpected = mem.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(("mem_" in k) or ("loop_bias" in k) for k in missing)
    ids = batch(plain.cfg)
    torch.testing.assert_close(plain(ids, n_loops=2)["logits"], mem(ids, n_loops=2)["logits"])


def test_every_token_goes_to_top_k_experts():
    cfg, model = make()
    for moe in model.moe_layers():
        moe.pop_load()
    model(batch(cfg, B=2, T=32), n_loops=2)
    for moe in model.moe_layers():
        assert moe.pop_load().sum().item() == 2 * 32 * cfg.top_k * 2  # tokens * k * loops


def test_balance_bias_moves_toward_balance():
    cfg, model = make()
    moe = model.moe_layers()[0]
    load = torch.tensor([10.0, 0.0, 5.0, 5.0])
    moe.update_balance_bias(load, rate=0.1)
    assert moe.balance_bias[0] < 0 < moe.balance_bias[1]  # busy down, idle up


def test_tiny_model_overfits_one_batch():
    cfg, model = make()
    ids = batch(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(60):
        losses = lm_losses(model(ids, n_loops=2), ids)
        loss = losses["lm"] + 0.3 * losses["mtp"]
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first, (first, loss.item())


def test_moe_output_independent_of_batch_size():
    cfg, model = make([])
    moe = model.eval().core.layers[0].moe
    x = torch.randn(1, 10, cfg.d_model)
    with torch.inference_mode():
        full = moe(x, None, 0)[0]
        one = torch.cat([moe(x[:, t : t + 1], None, 0)[0] for t in range(10)], 1)
    torch.testing.assert_close(full, one, atol=1e-6, rtol=1e-6)
