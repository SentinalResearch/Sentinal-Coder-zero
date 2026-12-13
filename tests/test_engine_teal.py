"""GraphEngine with the TEAL kernels must reproduce the hook-based TEAL simulation."""

from collections import defaultdict

import pytest
import torch

from sentinal.engine.graph import GraphEngine
from sentinal.engine.reference import ReferenceEngine
from sentinal.sparse.teal import Sparsifier, attach
from tests.test_engine_graph import decode
from tests.test_engine_parity import tiny

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="TEAL kernels need a GPU")


def sparse_model(levels):
    """tiny model with TEAL attached and thresholds calibrated on random tokens (no corpus)."""
    cfg, model = tiny("qkv_bias=true")
    model = model.cuda()
    sp = Sparsifier(levels)
    attach(model, sp)
    ids = torch.randint(0, cfg.vocab_size, (2, 24), device="cuda")
    sp.samples = defaultdict(list)
    with torch.no_grad():
        model(ids)
    for key, chunks in sp.samples.items():
        sp.thr[key] = torch.quantile(torch.cat(chunks), levels[key[0]]).item()
    sp.samples = None
    model._sparsifier = sp
    return cfg, model, sp


def test_teal_graph_decode_equals_hook_simulation():
    levels = {"qkv": 0.3, "gu": 0.3, "down": 0.3}
    cfg, model, sp = sparse_model(levels)
    ids = torch.randint(0, cfg.vocab_size, (1, 24), device="cuda")
    ref = decode(ReferenceEngine(model, max_len=32), ids, 6)  # hooks: masked_fill simulation
    eng = GraphEngine(model, max_len=32)
    assert eng.teal == ["gu/down", "qkv"]
    got = decode(eng, ids, 6)  # prefill: hooks, decode: sparse kernels in a CUDA graph
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)
    assert sum(float(v) for v in sp.zeroed.values()) > 0  # the simulation really dropped inputs


def test_teal_single_site_leaves_other_sites_dense():
    cfg, model, _ = sparse_model({"down": 0.4})
    ids = torch.randint(0, cfg.vocab_size, (1, 20), device="cuda")
    ref = decode(ReferenceEngine(model, max_len=32), ids, 5)
    eng = GraphEngine(model, max_len=32)
    assert eng.teal == ["gu/down"]
    torch.testing.assert_close(decode(eng, ids, 5), ref, atol=2e-3, rtol=2e-3)


def test_reference_fast_moe_still_applies_teal():
    """moe_fast=True must not silently skip TEAL (it used to go around forward_one)."""
    cfg, model, _ = sparse_model({"gu": 0.4, "down": 0.4})
    ids = torch.randint(0, cfg.vocab_size, (1, 20), device="cuda")
    ref = decode(ReferenceEngine(model, max_len=32), ids, 5)
    got = decode(ReferenceEngine(model, max_len=32, moe_fast=True), ids, 5)
    torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)
