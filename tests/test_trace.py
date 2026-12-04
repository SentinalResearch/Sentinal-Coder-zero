import json

import torch

from sentinal.engine.reference import ReferenceEngine
from sentinal.engine.sampling import GenConfig
from sentinal.engine.trace import TraceEngine, generate_traced
from tests.test_engine_parity import tiny


def test_recording_does_not_change_logits():
    cfg, model = tiny()
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    ref = ReferenceEngine(model, max_len=32).forward(ids)
    got = TraceEngine(model, max_len=32).forward(ids, record=True)
    torch.testing.assert_close(got, ref)


def test_last_pass_lens_equals_final_prediction():
    cfg, model = tiny()
    eng = TraceEngine(model, max_len=32, watch={"t7": 7})
    logits = eng.forward(torch.randint(0, cfg.vocab_size, (1, 12)), record=True)[0, -1]
    chosen = int(logits.argmax())
    rec = eng.record(logits, chosen)
    assert len(rec["passes"]) == eng.layout.n_passes
    last = rec["passes"][-1]
    assert last["lens"]["rank_chosen"] == 0
    assert abs(last["lens"]["p_chosen"] - rec["final"]["top"][0]["p"]) < 1e-3
    assert last["watch"]["t7"] == rec["final"]["watch"]["t7"]
    core = [p for p in rec["passes"] if "moe" in p]
    assert len(core) == cfg.n_core * cfg.max_loops
    assert all(len(p["moe"]["experts"]) == cfg.top_k for p in core)
    assert all("attn" in p for p in rec["passes"])


def test_generate_traced_writes_jsonl(tmp_path):
    cfg, model = tiny()
    eng = TraceEngine(model, max_len=64)
    out = tmp_path / "t.jsonl"
    toks = generate_traced(eng, list(range(1, 9)), GenConfig(max_new_tokens=5), out)
    lines = [json.loads(l) for l in out.open()]
    assert lines[0]["type"] == "meta" and len(lines) == 1 + len(toks) == 6
    assert [l["token_id"] for l in lines[1:]] == toks
    assert lines[1]["position"] == 7 and lines[2]["position"] == 8
