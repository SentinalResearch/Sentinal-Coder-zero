"""The engine must reproduce model.forward exactly: full prefill, token-by-token decode,
chunked prefill, sliding windows, routing memory, cache reuse."""

import torch

from sentinal.engine.moe_fast import moe_gather
from sentinal.engine.reference import ReferenceEngine
from tests.test_sentinal_model import make

ATOL = RTOL = 1e-4


def tiny(*extra):
    # windows smaller than the sequence + a global layer, so every mask path runs
    cfg, model = make(["min_loops=2", "max_loops=2", "sliding_window=8", "global_every=2", *extra])
    return cfg, model.eval()


def full_logits(model, ids):
    with torch.inference_mode():
        return model(ids, n_loops=2)["logits"]


def test_prefill_equals_model():
    cfg, model = tiny()
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    eng = ReferenceEngine(model, max_len=32)
    torch.testing.assert_close(eng.forward(ids), full_logits(model, ids), atol=ATOL, rtol=RTOL)


def test_decode_token_by_token_equals_model():
    cfg, model = tiny()
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    ref = full_logits(model, ids)
    eng = ReferenceEngine(model, max_len=32)
    got = [eng.forward(ids[:, :6])]  # prompt
    for t in range(6, 20):  # then one token at a time
        got.append(eng.forward(ids[:, t : t + 1]))
    torch.testing.assert_close(torch.cat(got, 1), ref, atol=ATOL, rtol=RTOL)


def test_chunked_prefill_equals_model():
    cfg, model = tiny()
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    eng = ReferenceEngine(model, max_len=32)
    got = torch.cat(
        [eng.forward(ids[:, :7]), eng.forward(ids[:, 7:13]), eng.forward(ids[:, 13:])], 1
    )
    torch.testing.assert_close(got, full_logits(model, ids), atol=ATOL, rtol=RTOL)


def test_routing_memory_through_engine():
    cfg, model = tiny("routing_memory=true")
    for layer in model.core.layers:
        layer.moe.mem_proj.data.normal_(0, 5.0)  # make memory matter
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    eng = ReferenceEngine(model, max_len=32)
    got = torch.cat(
        [eng.forward(ids[:, :5])] + [eng.forward(ids[:, t : t + 1]) for t in range(5, 16)], 1
    )
    torch.testing.assert_close(got, full_logits(model, ids), atol=ATOL, rtol=RTOL)


def test_reset_reuses_cache():
    cfg, model = tiny()
    a, b = (torch.randint(0, cfg.vocab_size, (1, 12)) for _ in range(2))
    eng = ReferenceEngine(model, max_len=32)
    eng.forward(a)
    eng.reset()
    torch.testing.assert_close(eng.forward(b), full_logits(model, b), atol=ATOL, rtol=RTOL)


def test_moe_gather_equals_moe():
    cfg, model = tiny()
    x = torch.randn(1, 1, cfg.d_model)
    for k_rt, rescale in ((cfg.top_k, True), (1, False)):
        model.set_top_k(k_rt, rescale=rescale)
        for layer in model.core.layers:
            for loop in range(cfg.max_loops):
                with torch.inference_mode():
                    ref = layer.moe(x, None, loop)
                    got = moe_gather(layer.moe, x, None, loop)
                torch.testing.assert_close(got[0], ref[0], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(got[2], ref[2])


def test_decode_with_fast_moe_equals_model():
    cfg, model = tiny()
    ids = torch.randint(0, cfg.vocab_size, (1, 20))
    ref = full_logits(model, ids)
    eng = ReferenceEngine(model, max_len=32, moe_fast=True)
    got = [eng.forward(ids[:, :6])] + [eng.forward(ids[:, t : t + 1]) for t in range(6, 20)]
    torch.testing.assert_close(torch.cat(got, 1), ref, atol=ATOL, rtol=RTOL)
