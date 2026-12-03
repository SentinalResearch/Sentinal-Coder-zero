"""Routing memory: identity at init, learns, conditions loop 2, never leaks across tokens/sequences."""

import torch

from tests.test_sentinal_model import make


def mem_layers(model):
    return [l.moe for l in model.core.layers if l.moe.routing_memory]


def test_memory_is_identity_at_init():
    cfg, model = make(["routing_memory=true", "min_loops=2", "max_loops=2"])
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.inference_mode():
        on = model(ids, n_loops=2)["logits"]
        for m in mem_layers(model):
            m.routing_memory = False
        off = model(ids, n_loops=2)["logits"]
    torch.testing.assert_close(on, off)


def test_memory_gets_gradient_from_step_one():
    cfg, model = make(["routing_memory=true", "min_loops=2", "max_loops=2"])
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    model(ids, n_loops=2)["logits"].float().logsumexp(-1).mean().backward()
    assert any(m.mem_proj.grad.abs().sum() > 0 for m in mem_layers(model)), "U never learns"


def test_memory_changes_output_when_U_is_nonzero():
    cfg, model = make(["routing_memory=true", "min_loops=2", "max_loops=2"])
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.inference_mode():
        before = model(ids, n_loops=2)["logits"]
        for m in mem_layers(model):
            m.mem_proj.normal_(0, 5.0)
        after = model(ids, n_loops=2)["logits"]
    assert not torch.allclose(before, after), "memory has no effect on loop 2"


def test_memory_never_leaks_between_tokens_or_sequences():
    cfg, model = make(["routing_memory=true", "min_loops=2", "max_loops=2"])
    model.eval()
    for m in mem_layers(model):
        m.mem_proj.data.normal_(0, 5.0)
    a = torch.randint(0, cfg.vocab_size, (1, 16))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % cfg.vocab_size              # change only the last token
    with torch.inference_mode():
        la, lb = model(a, n_loops=2)["logits"], model(b, n_loops=2)["logits"]
        both = model(torch.cat([a, b]), n_loops=2)["logits"]  # same two sequences as one batch
    torch.testing.assert_close(la[:, :-1], lb[:, :-1])       # earlier tokens unaffected
    torch.testing.assert_close(both, torch.cat([la, lb]), atol=1e-5, rtol=1e-5)
