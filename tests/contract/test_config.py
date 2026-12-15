"""Contract tests for strict YAML experiment configuration (contracts/experiment-config.md)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from tnllm.config import ConfigError, ExperimentConfig, load_config, validate_config


def _valid_config_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "tucano160m-ffn-late",
        "seed": 1234,
        "model": {
            "id": "TucanoBR/Tucano-160m",
            "revision": "abcdef1234567890",
            "license": "apache-2.0",
            "dtype": "bfloat16",
        },
        "variants": [
            {"kind": "dense"},
            {
                "kind": "mpo",
                "targets": ["model.layers.[8-11].mlp.*_proj"],
                "bond_dim": 32,
                "factors": 3,
                "heal": "short",
                "quantize_remaining": "none",
            },
            {"kind": "int8"},
            {"kind": "nf4"},
            {"kind": "svd_flat", "match_bytes_of": "mpo[0]"},
        ],
        "evaluation": {
            "perplexity": {
                "dataset": "wikimedia/wikipedia",
                "config": "20231101.pt",
                "revision": "fedcba0987654321",
                "split_rule": "hash(title) % 10 == 0",
                "max_tokens": 50000,
                "context": 1024,
                "stride": 512,
            },
            "harness": {
                "repo_commit": "ab24923bb1fd9d840c59ce482c144f176f078a7a",
                "tasks": ["faquad_nli"],
                "limit": None,
            },
            "speed": {
                "context": 512,
                "new_tokens": 128,
                "warmup": 3,
                "repeats": 10,
            },
        },
        "heal": [
            {
                "id": "short",
                "tokens": 2000000,
                "seq_len": 512,
                "lr": 1.0e-4,
                "max_minutes": 120,
            }
        ],
        "resources": {
            "min_free_ram_mb": 1500,
            "min_free_vram_mb": 2000,
        },
    }


def test_valid_config_loads_from_utf8_yaml(tmp_path: Path):
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        yaml.safe_dump(_valid_config_dict(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.schema_version == 1
    assert cfg.name == "tucano160m-ffn-late"
    assert cfg.model.revision == "abcdef1234567890"
    assert len(cfg.variants) == 5
    assert cfg.variants[1].bond_dim == 32
    assert cfg.variants[1].heal == "short"


def test_config_without_model_revision_fails():
    data = _valid_config_dict()
    del data["model"]["revision"]
    with pytest.raises(ConfigError, match="revision"):
        validate_config(data)


def test_config_with_empty_model_revision_fails():
    data = _valid_config_dict()
    data["model"]["revision"] = "   "
    with pytest.raises(ConfigError, match="model.revision"):
        validate_config(data)


def test_config_without_dataset_revision_fails():
    data = _valid_config_dict()
    del data["evaluation"]["perplexity"]["revision"]
    with pytest.raises(ConfigError, match="revision"):
        validate_config(data)


def test_config_rejects_unknown_fields_strictly():
    data = _valid_config_dict()
    data["unexpected_top_field"] = True
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(data)

    data_model = _valid_config_dict()
    data_model["model"]["extra"] = 123
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(data_model)

    data_var = _valid_config_dict()
    data_var["variants"][0]["extra_flag"] = "nope"
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(data_var)


def test_config_rejects_unsupported_schema_version():
    data = _valid_config_dict()
    data["schema_version"] = 2
    with pytest.raises(ConfigError, match="schema_version"):
        validate_config(data)


def test_config_rejects_unknown_heal_reference():
    data = _valid_config_dict()
    data["variants"][1]["heal"] = "nonexistent"
    with pytest.raises(ConfigError, match="unknown heal id"):
        validate_config(data)


def test_config_rejects_stride_greater_than_context():
    data = _valid_config_dict()
    data["evaluation"]["perplexity"]["stride"] = 2048
    with pytest.raises(ConfigError, match="stride"):
        validate_config(data)


def test_config_accepts_per_pattern_bond_dim_map():
    data = copy.deepcopy(_valid_config_dict())
    data["variants"][1]["bond_dim"] = {
        "model.layers.8.*": 32,
        "model.layers.9.*": 16,
    }
    cfg = validate_config(data)
    assert cfg.variants[1].bond_dim == {
        "model.layers.8.*": 32,
        "model.layers.9.*": 16,
    }
