"""Integration tests for lm-evaluation-harness-pt wrapper (faquad_nli, pilot mode, JSON schema)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tnllm.evaluate.harness import (
    DEFAULT_PILOT_LIMIT,
    INVALID_FALLBACK,
    PINNED_HARNESS_COMMIT,
    HarnessError,
    count_invalid_responses,
    extract_harness_results,
    get_installed_harness_commit,
    resolve_limit,
    run_harness,
    verify_harness_commit,
)
from tnllm.results import read_result, validate_result, write_result


def _base_result_with_harness(harness_block: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "experiment": "tucano160m-pilot",
        "variant": {"kind": "dense", "label": "dense", "params": {}},
        "model": {
            "id": "TucanoBR/Tucano-160m",
            "revision": "abcdef1234567890",
            "license": "apache-2.0",
            "dtype": "bfloat16",
        },
        "size": {
            "params_total": 160000000,
            "params_compressed_layers_before": 0,
            "params_compressed_layers_after": 0,
            "weight_bytes": 320000000,
            "compression_ratio_vs_dense": 1.0,
            "per_layer": [],
        },
        "quality": {
            "perplexity": {"value": 18.2, "tokens": 10000, "nll_per_byte": 0.71},
            "harness": harness_block,
        },
        "speed": {
            "ttft_ms": {"median": 11.0, "std": 0.4},
            "prefill_tok_s": {"median": 46545.0, "std": 100.0},
            "decode_tok_s": {"median": 102.0, "std": 2.0},
        },
        "memory": {
            "peak_vram_mb": 1100,
            "peak_ram_mb": 1900,
            "compress_peak_vram_mb": 0,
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
        "duration_s": 12.3,
        "missing": {},
    }


def test_installed_harness_matches_pinned_commit():
    installed = get_installed_harness_commit()
    assert installed == PINNED_HARNESS_COMMIT
    assert verify_harness_commit(PINNED_HARNESS_COMMIT) == PINNED_HARNESS_COMMIT


def test_verify_harness_commit_rejects_wrong_or_missing_commit():
    with pytest.raises(HarnessError, match="commit mismatch"):
        verify_harness_commit("0" * 40)

    with pytest.raises(HarnessError, match="commit mismatch"):
        verify_harness_commit(PINNED_HARNESS_COMMIT, installed_commit="1" * 40)


def test_faquad_nli_task_exists_and_uses_similar_label_filter():
    import importlib.util

    spec = importlib.util.find_spec("lm_eval")
    assert spec is not None and spec.origin is not None
    task_yaml = Path(spec.origin).parent / "tasks" / "portuguese" / "faquad_nli.yaml"
    assert task_yaml.is_file(), f"missing faquad_nli.yaml at {task_yaml}"
    content = task_yaml.read_text(encoding="utf-8")
    assert "task: faquad_nli" in content
    assert "find_similar_label" in content
    assert "f1_macro" in content
    assert "metric: acc" in content


def test_pilot_mode_limits_samples_counts_invalid_and_writes_valid_result_json(tmp_path: Path):
    captured: dict[str, Any] = {}

    def _fake_simple_evaluate(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "results": {
                "faquad_nli": {
                    "alias": "faquad_nli",
                    "f1_macro,all": 0.625,
                    "f1_macro_stderr,all": 0.11,
                    "acc,all": 0.75,
                    "acc_stderr,all": 0.10,
                    "samples": 4,
                }
            },
            "samples": {
                "faquad_nli": [
                    {"doc_id": 0, "target": "Sim", "filtered_resps": ["Sim"]},
                    {"doc_id": 1, "target": "Não", "filtered_resps": ["Não"]},
                    {"doc_id": 2, "target": "Sim", "filtered_resps": [INVALID_FALLBACK]},
                    {"doc_id": 3, "target": "Não", "filtered_resps": ["   "]},
                ]
            },
        }

    harness_out = run_harness(
        model="dummy",
        tasks=("faquad_nli",),
        pilot=True,
        pilot_limit=4,
        expected_commit=PINNED_HARNESS_COMMIT,
        simple_evaluate_fn=_fake_simple_evaluate,
    )

    assert captured["tasks"] == ["faquad_nli"]
    assert captured["limit"] == 4
    assert captured["log_samples"] is True

    assert harness_out == {
        "faquad_nli": {
            "f1_macro": 0.625,
            "accuracy": 0.75,
            "n": 4,
            "invalid": 2,
        }
    }

    # Verify the harness output plugs cleanly into the results-schema JSON contract
    result_payload = _base_result_with_harness(harness_out)
    out_path = tmp_path / "results" / "tucano160m-pilot" / "dense.json"
    write_result(result_payload, out_path)
    reloaded = read_result(out_path)
    assert reloaded["quality"]["harness"]["faquad_nli"] == {
        "f1_macro": 0.625,
        "accuracy": 0.75,
        "n": 4,
        "invalid": 2,
    }
    validate_result(reloaded)


def test_resolve_limit_pilot_and_full_modes():
    assert resolve_limit(limit=None, pilot=False) is None
    assert resolve_limit(limit=50, pilot=False) == 50
    assert resolve_limit(limit=None, pilot=True) == DEFAULT_PILOT_LIMIT
    assert resolve_limit(limit=100, pilot=True, pilot_limit=15) == 15
    assert resolve_limit(limit=5, pilot=True, pilot_limit=15) == 5


def test_count_invalid_responses_edge_cases():
    samples = [
        {"filtered_resps": ["Sim"]},
        {"filtered_resps": ["Não"]},
        {"filtered_resps": ["[invalid]"]},
        {"filtered_resps": [""]},
        {"filtered_resps": []},
        {"filtered_resps": None},
        {},
    ]
    assert count_invalid_responses(samples) == 5


def test_extract_harness_results_rejects_missing_task():
    with pytest.raises(HarnessError, match="faquad_nli"):
        extract_harness_results({"results": {}, "samples": {}}, tasks=["faquad_nli"])


@pytest.mark.slow
def test_real_lm_eval_faquad_nli_pilot_with_stub_lm():
    """End-to-end slow test running real lm_eval.simple_evaluate on faquad_nli (limit=2)."""
    from lm_eval.api.model import LM

    class _StubLM(LM):
        def loglikelihood(self, requests):
            return [(0.0, True) for _ in requests]

        def loglikelihood_rolling(self, requests):
            return [0.0 for _ in requests]

        def generate_until(self, requests):
            # Alternate between valid answer and garbage to exercise invalid counting
            return ["Sim" if i % 2 == 0 else "xyz123???" for i, _ in enumerate(requests)]

    out = run_harness(
        model=_StubLM(),
        tasks=("faquad_nli",),
        pilot=True,
        pilot_limit=2,
        num_fewshot=0,
        expected_commit=PINNED_HARNESS_COMMIT,
    )
    assert out["faquad_nli"]["n"] == 2
    assert out["faquad_nli"]["invalid"] == 1
    assert 0.0 <= out["faquad_nli"]["accuracy"] <= 1.0
    assert 0.0 <= out["faquad_nli"]["f1_macro"] <= 1.0
