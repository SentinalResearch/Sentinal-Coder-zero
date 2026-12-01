import json

import pytest

from sentinal.config import QwenDonorConfig, SentinalConfig, load_yaml


def test_tiny_loads_and_counts():
    cfg = load_yaml(SentinalConfig, "configs/sentinal_tiny.yaml")
    c = cfg.param_counts()
    assert 0 < c["active"] < c["total"]


def test_overrides_and_routing_memory_adds_params():
    base = load_yaml(SentinalConfig, "configs/sentinal_tiny.yaml")
    mem = load_yaml(
        SentinalConfig, "configs/sentinal_tiny.yaml", ["routing_memory=true"]
    )
    assert mem.routing_memory is True
    assert mem.param_counts()["total"] > base.param_counts()["total"]


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("d_modle: 64\n")  # typo on purpose
    with pytest.raises(KeyError):
        load_yaml(SentinalConfig, p)


def test_invalid_shapes_rejected():
    with pytest.raises(AssertionError):
        SentinalConfig(n_heads=12, n_kv_heads=5).validate()


def test_qwen_from_hf(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1e6,
                "max_position_embeddings": 4096,
                "tie_word_embeddings": True,
                "model_type": "qwen2",  # extra keys are fine here
            }
        )
    )
    cfg = QwenDonorConfig.from_hf(tmp_path)
    assert cfg.head_dim == 32 and cfg.qkv_bias
