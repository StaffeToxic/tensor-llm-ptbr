"""Integration tests for tnllm CLI (compress, evaluate, run) and pilot config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from tnllm.cli import _evaluate_variants, main
from tnllm.config import load_config
from tnllm.results import read_result


REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_CONFIG = REPO_ROOT / "configs" / "tucano160m-pilot.yaml"


def _make_tiny_local_model(model_dir: Path) -> None:
    torch.manual_seed(42)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )
    )
    model.save_pretrained(model_dir, safe_serialization=True)
    vocab = {
        "[PAD]": 0,
        "[BOS]": 1,
        "[EOS]": 2,
        "[UNK]": 3,
        "olá": 4,
        "mundo": 5,
        "brasil": 6,
        "português": 7,
        "redes": 8,
        "tensoriais": 9,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    tok.save_pretrained(model_dir)


def _write_tiny_config(
    cfg_path: Path,
    model_dir: Path,
    *,
    min_free_ram_mb: int = 0,
    include_revision: bool = True,
) -> None:
    model_block: dict[str, Any] = {
        "id": str(model_dir),
        "license": "apache-2.0",
        "dtype": "float32",
    }
    if include_revision:
        model_block["revision"] = "main"

    data = {
        "schema_version": 1,
        "name": "tiny-cli-test",
        "seed": 1234,
        "model": model_block,
        "variants": [
            {"kind": "dense", "label": "dense"},
            {
                "kind": "mpo",
                "label": "mpo-chi4",
                "targets": ["model.layers.1.mlp.*_proj"],
                "bond_dim": 4,
                "factors": 2,
                "heal": None,
                "quantize_remaining": "none",
            },
            {
                "kind": "svd_flat",
                "label": "svd-flat-chi4",
                "match_bytes_of": "mpo-chi4",
            },
        ],
        "evaluation": {
            "perplexity": {
                "dataset": "local/mock",
                "config": None,
                "revision": "local-rev",
                "split_rule": "hash(title) % 10 == 0",
                "max_tokens": 30,
                "context": 12,
                "stride": 6,
            },
            "harness": {
                "repo_commit": "ab24923bb1fd9d840c59ce482c144f176f078a7a",
                "tasks": ["faquad_nli"],
                "limit": 2,
            },
            "speed": {
                "context": 8,
                "new_tokens": 4,
                "warmup": 1,
                "repeats": 2,
            },
        },
        "resources": {
            "min_free_ram_mb": min_free_ram_mb,
            "min_free_vram_mb": 0,
        },
    }
    cfg_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def test_pilot_config_yaml_is_valid():
    cfg = load_config(PILOT_CONFIG)
    assert cfg.name == "tucano160m-pilot"
    assert cfg.model.id == "TucanoBR/Tucano-160m"
    assert [v.label for v in cfg.variants] == [
        "dense",
        "mpo-chi16",
        "mpo-chi32",
        "mpo-chi64",
        "int8",
        "nf4",
        "svd-flat-chi32",
    ]


def test_cli_returns_exit_code_2_on_sabotaged_config(tmp_path: Path):
    model_dir = tmp_path / "model"
    cfg_path = tmp_path / "bad.yaml"
    _write_tiny_config(cfg_path, model_dir, include_revision=False)

    assert main(["run", str(cfg_path)]) == 2
    assert main(["compress", str(cfg_path), "--variant", "mpo-chi4", "--out", str(tmp_path / "out")]) == 2
    assert main(["evaluate", str(cfg_path)]) == 2


def test_cli_returns_exit_code_3_on_insufficient_memory(tmp_path: Path):
    model_dir = tmp_path / "model"
    cfg_path = tmp_path / "oom.yaml"
    _write_tiny_config(cfg_path, model_dir, min_free_ram_mb=999_999_999)

    assert main(["run", str(cfg_path), "--device", "cpu"]) == 3
    assert main(["compress", str(cfg_path), "--variant", "mpo-chi4", "--out", str(tmp_path / "out"), "--device", "cpu"]) == 3


def test_cli_compress_and_evaluate_pipeline_offline(tmp_path: Path):
    model_dir = tmp_path / "tiny_model"
    _make_tiny_local_model(model_dir)
    cfg_path = tmp_path / "tiny.yaml"
    _write_tiny_config(cfg_path, model_dir)

    ckpt_dir = tmp_path / "ckpt"
    rc = main(
        [
            "compress",
            str(cfg_path),
            "--variant",
            "mpo-chi4",
            "--out",
            str(ckpt_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert (ckpt_dir / "tnllm.json").is_file()
    assert (ckpt_dir / "mpo_cores.safetensors").is_file()

    cfg = load_config(cfg_path)
    results_dir = tmp_path / "results"
    written = _evaluate_variants(
        cfg,
        list(cfg.variants),
        results_dir=results_dir,
        pilot=True,
        device="cpu",
        text_provider=lambda _ppl_cfg: [
            "olá mundo brasil português redes tensoriais " * 4
        ],
        harness_runner=lambda *a, **kw: {
            "faquad_nli": {"f1_macro": 0.5, "accuracy": 0.5, "n": 2, "invalid": 0}
        },
    )
    assert len(written) == 3

    dense_res = read_result(results_dir / "tiny-cli-test" / "dense.json")
    mpo_res = read_result(results_dir / "tiny-cli-test" / "mpo-chi4.json")
    svd_res = read_result(results_dir / "tiny-cli-test" / "svd-flat-chi4.json")

    assert mpo_res["size"]["weight_bytes"] < dense_res["size"]["weight_bytes"]
    rel_diff = (
        abs(svd_res["size"]["weight_bytes"] - mpo_res["size"]["weight_bytes"])
        / mpo_res["size"]["weight_bytes"]
    )
    assert rel_diff <= 0.02
