"""The trimmed tokenizer must be lossless, keep special tokens, and barely grow token counts."""

import json

import pytest
import torch
from tokenizers import Tokenizer

from sentinal import paths
from sentinal.transplant.vocab_trim import count_tokens, plan_trim, trim_embeddings

DONOR = paths.donor("Qwen2.5-Coder-0.5B")
CALIB = paths.CALIB / "python_calib_v0.jsonl"
pytestmark = pytest.mark.skipif(
    not (DONOR.exists() and CALIB.exists()), reason="needs donor + calibration set"
)


@pytest.fixture(scope="module")
def trimmed():
    from sentinal.data.calib import read_calib

    texts = read_calib(CALIB, limit=600)
    tok_json = json.loads((DONOR / "tokenizer.json").read_text())
    old = Tokenizer.from_file(str(DONOR / "tokenizer.json"))
    new_json, kept = plan_trim(tok_json, count_tokens(old, texts[:500]), target_size=32_000)
    return old, Tokenizer.from_str(json.dumps(new_json)), kept, texts[500:]


def test_size_and_unique(trimmed):
    _, new, kept, _ = trimmed
    assert len(kept) <= 32_000 and len(set(kept)) == len(kept)
    assert new.get_vocab_size() == len(kept)


def test_lossless_roundtrip(trimmed):
    _, new, _, held_out = trimmed
    for text in held_out + ["emoji 🚀 and ünïcödé and \t tabs\n", "x = 'a' * 10**6"]:
        assert (
            new.decode(new.encode(text, add_special_tokens=False).ids, skip_special_tokens=False)
            == text
        )


def test_special_tokens_kept(trimmed):
    old, new, kept, _ = trimmed
    for t in ["<|endoftext|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]:
        new_id = new.token_to_id(t)
        assert new_id is not None and kept[new_id] == old.token_to_id(t)


def test_token_count_grows_little(trimmed):
    old, new, _, held_out = trimmed
    o = sum(len(e.ids) for e in old.encode_batch(held_out, add_special_tokens=False))
    n = sum(len(e.ids) for e in new.encode_batch(held_out, add_special_tokens=False))
    assert n / o < 1.05, n / o


def test_embedding_rows_follow_kept_ids(trimmed):
    _, _, kept, _ = trimmed
    emb = torch.arange(151_936 * 2, dtype=torch.float32).view(151_936, 2)
    out = trim_embeddings(emb, kept)
    assert out.shape == (len(kept), 2) and torch.equal(out[5], emb[kept[5]])
