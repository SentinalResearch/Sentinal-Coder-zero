import pytest
import torch

from sentinal.engine.graph import GraphEngine
from sentinal.engine.reference import ReferenceEngine
from tests.test_engine_parity import tiny

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")


def decode(eng, ids, n_prompt):
    out = [eng.forward(ids[:, :n_prompt])]
    out += [eng.forward(ids[:, t : t + 1]) for t in range(n_prompt, ids.shape[1])]
    return torch.cat(out, 1)


def test_graph_decode_equals_reference():
    cfg, model = tiny()
    model = model.cuda()
    ids = torch.randint(0, cfg.vocab_size, (1, 24), device="cuda")
    ref = decode(ReferenceEngine(model, max_len=32), ids, 6)
    eng = GraphEngine(model, max_len=32)
    torch.testing.assert_close(decode(eng, ids, 6), ref, atol=1e-4, rtol=1e-4)
    # same recording, new prompt after reset
    ids2 = torch.randint(0, cfg.vocab_size, (1, 20), device="cuda")
    eng.reset()
    torch.testing.assert_close(
        decode(eng, ids2, 9),
        decode(ReferenceEngine(model, max_len=32), ids2, 9),
        atol=1e-4,
        rtol=1e-4,
    )


def test_graph_with_triton_moe_equals_reference():
    cfg, model = tiny()
    model = model.cuda()
    ids = torch.randint(0, cfg.vocab_size, (1, 24), device="cuda")
    ref = decode(ReferenceEngine(model, max_len=32), ids, 6)
    got = decode(GraphEngine(model, max_len=32, triton_moe=True), ids, 6)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
