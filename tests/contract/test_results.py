"""Contract tests for result JSON schema, writer, environment, and git_dirty (contracts/results-schema.md)."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tnllm.results import (
    ResultValidationError,
    collect_environment,
    is_git_dirty,
    read_result,
    validate_result,
    write_result,
)


def _valid_result_dict() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "tucano160m-ffn-late",
        "variant": {
            "kind": "mpo",
            "label": "mpo-chi32",
            "params": {"bond_dim": 32, "factors": 3, "targets": ["model.layers.8.mlp.*"]},
        },
        "model": {
            "id": "TucanoBR/Tucano-160m",
            "revision": "abcdef1234567890",
            "license": "apache-2.0",
            "dtype": "bfloat16",
        },
        "size": {
            "params_total": 160000000,
            "params_compressed_layers_before": 10000000,
            "params_compressed_layers_after": 5000000,
            "weight_bytes": 300000000,
            "compression_ratio_vs_dense": 1.07,
            "per_layer": [
                {
                    "name": "model.layers.8.mlp.up_proj",
                    "before": 2359296,
                    "after": 1179648,
                    "bond_dim": 32,
                    "padding": [0, 0],
                }
            ],
        },
        "quality": {
            "perplexity": {"value": 18.5, "tokens": 50000, "nll_per_byte": 0.72},
            "harness": {
                "faquad_nli": {
                    "f1_macro": 0.61,
                    "accuracy": 0.64,
                    "n": 100,
                    "invalid": 0,
                }
            },
        },
        "speed": {
            "ttft_ms": {"median": 12.4, "std": 0.5},
            "prefill_tok_s": {"median": 41290.3, "std": 120.1},
            "decode_tok_s": {"median": 95.2, "std": 2.3},
        },
        "memory": {
            "peak_vram_mb": 1200,
            "peak_ram_mb": 2100,
            "compress_peak_vram_mb": 1500,
        },
        "heal": None,
        "environment": {
            "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "driver": "591.86",
            "cuda": "12.8",
            "python": "3.12.13",
            "torch": "2.9.1+cu128",
            "transformers": "4.57.6",
            "bitsandbytes": "0.49.2",
            "tnllm": "0.1.0",
            "git_commit": "0123456789abcdef",
            "git_dirty": False,
            "os": "Windows-11",
        },
        "seed": 1234,
        "started_at": "2026-12-15T00:00:00Z",
        "duration_s": 42.5,
        "missing": {},
    }


def test_write_and_read_result_utf8_lf_sorted_keys(tmp_path: Path):
    data = _valid_result_dict()
    out_file = tmp_path / "results" / "exp" / "mpo-chi32.json"
    write_result(data, out_file)

    raw_bytes = out_file.read_bytes()
    assert b"\r\n" not in raw_bytes
    text = raw_bytes.decode("utf-8")
    assert text.endswith("\n")

    parsed = json.loads(text)
    assert list(parsed.keys()) == sorted(parsed.keys())

    loaded = read_result(out_file)
    assert loaded == data


def test_null_field_without_missing_entry_fails():
    data = _valid_result_dict()
    data["quality"]["harness"] = None
    with pytest.raises(ResultValidationError, match="quality.harness"):
        validate_result(data)

    data2 = _valid_result_dict()
    data2["speed"]["decode_tok_s"] = None
    with pytest.raises(ResultValidationError, match="speed.decode_tok_s"):
        validate_result(data2)

    data3 = _valid_result_dict()
    data3["memory"]["compress_peak_vram_mb"] = None
    with pytest.raises(ResultValidationError, match="memory.compress_peak_vram_mb"):
        validate_result(data3)


def test_null_field_with_missing_explanation_passes():
    data = _valid_result_dict()
    data["quality"]["harness"] = None
    data["speed"] = None
    data["missing"] = {
        "quality.harness": "pilot run without harness",
        "speed": "skipped in unit test",
    }
    validated = validate_result(data)
    assert validated["quality"]["harness"] is None
    assert validated["speed"] is None


def test_omitted_required_key_fails_even_with_missing_note():
    data = _valid_result_dict()
    del data["quality"]["perplexity"]
    data["missing"]["quality.perplexity"] = "omitted"
    with pytest.raises(ResultValidationError, match="missing required field"):
        validate_result(data)


def test_unknown_field_fails():
    data = _valid_result_dict()
    data["extra_key"] = "not allowed"
    with pytest.raises(ResultValidationError, match="unknown field"):
        validate_result(data)


def test_heal_block_validation():
    data = _valid_result_dict()
    data["heal"] = {
        "tokens": 2000000,
        "seq_len": 512,
        "minutes": 18.4,
        "peak_vram_mb": 4200,
        "dataset_revision": "fedcba0987654321",
        "perplexity_before": 22.1,
        "perplexity_after": 19.3,
    }
    assert validate_result(data)["heal"]["tokens"] == 2000000

    broken = copy.deepcopy(data)
    del broken["heal"]["perplexity_after"]
    with pytest.raises(ResultValidationError, match="perplexity_after"):
        validate_result(broken)


def test_collect_environment_integrates_with_schema():
    env, env_missing = collect_environment()
    data = _valid_result_dict()
    data["environment"] = env
    data["missing"] = env_missing
    validated = validate_result(data)
    assert validated["environment"]["python"]
    assert validated["environment"]["torch"]
    assert isinstance(validated["environment"]["git_dirty"], bool)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_git_dirty_ignores_pipeline_outputs_and_detects_code_changes(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")

    (repo / "src").mkdir()
    (repo / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "results" / "exp").mkdir(parents=True)
    (repo / "results" / "exp" / "dense.json").write_text("{}\n", encoding="utf-8")
    (repo / "docs" / "figures").mkdir(parents=True)
    (repo / "docs" / "figures" / "chart.svg").write_text("<svg/>\n", encoding="utf-8")
    (repo / "docs" / "resultados.md").write_text("# Resultados\n", encoding="utf-8")
    (repo / "README.md").write_text(
        "# Titulo\n\n<!-- results:start -->\nold\n<!-- results:end -->\n\nFooter\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "chore: init")

    assert is_git_dirty(repo) is False

    # Pipeline outputs must NOT mark git_dirty = True (analysis.md A1)
    (repo / "results" / "exp" / "dense.json").write_text('{"v": 2}\n', encoding="utf-8")
    (repo / "docs" / "figures" / "chart.svg").write_text("<svg><g/></svg>\n", encoding="utf-8")
    (repo / "docs" / "resultados.md").write_text("# Resultados\nupdated\n", encoding="utf-8")
    (repo / "README.md").write_text(
        "# Titulo\n\n<!-- results:start -->\nnew table\n<!-- results:end -->\n\nFooter\n",
        encoding="utf-8",
    )
    assert is_git_dirty(repo) is False

    # Editing README outside markers MUST mark git_dirty = True
    (repo / "README.md").write_text(
        "# Titulo alterado\n\n<!-- results:start -->\nnew table\n<!-- results:end -->\n\nFooter\n",
        encoding="utf-8",
    )
    assert is_git_dirty(repo) is True

    # Restore README and modify tracked source file -> MUST mark git_dirty = True
    _git(repo, "checkout", "--", "README.md")
    assert is_git_dirty(repo) is False
    (repo / "src" / "app.py").write_text("x = 2\n", encoding="utf-8")
    assert is_git_dirty(repo) is True
