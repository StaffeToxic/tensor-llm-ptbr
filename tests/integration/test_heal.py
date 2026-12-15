"""Integration tests for MPO core recovery training ('healing') and disjoint splits (T011)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from tnllm.cli import _cmd_heal, main
from tnllm.compress import CompressionSpec, compress
from tnllm.heal import (
    DataLeakageError,
    HealBudget,
    assert_disjoint_splits,
    heal_model,
    is_eval_row,
    is_heal_row,
)
from tnllm.mpo_linear import MPOLinear
from tnllm.results import read_result


def _make_tiny_llama_and_tokenizer(seed: int = 123) -> tuple[LlamaForCausalLM, PreTrainedTokenizerFast]:
    torch.manual_seed(seed)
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
    vocab = {
        "[PAD]": 0,
        "[BOS]": 1,
        "[EOS]": 2,
        "[UNK]": 3,
        "o": 4,
        "modelo": 5,
        "comprime": 6,
        "pesos": 7,
        "em": 8,
        "redes": 9,
        "tensoriais": 10,
        "para": 11,
        "português": 12,
        "rápido": 13,
        "leve": 14,
        "claro": 15,
        "brasil": 16,
        "ciencia": 17,
        "dados": 18,
        "texto": 19,
        "simples": 20,
        "aberto": 21,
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
    return model, tok


def test_disjoint_split_by_hash_passes_and_sabotaged_repeated_item_fails():
    rows = [
        {"title": f"Artigo {i}", "text": f"o modelo comprime pesos em redes tensoriais {i}"}
        for i in range(60)
    ]
    rule = "hash(title) % 10 == 0"
    eval_texts = [r["text"] for r in rows if is_eval_row(r, rule)]
    train_texts = [r["text"] for r in rows if is_heal_row(r, rule)]

    assert eval_texts and train_texts
    n_train, n_eval = assert_disjoint_splits(train_texts, eval_texts)
    assert n_train == len(train_texts)
    assert n_eval == len(eval_texts)

    # Sabotaged corpus: inject 1 repeated item from evaluation into training
    sabotaged_train = [*train_texts, eval_texts[0]]
    with pytest.raises(DataLeakageError, match="Sobreposição"):
        assert_disjoint_splits(sabotaged_train, eval_texts)


def test_heal_model_rejects_overlapping_train_and_eval_item():
    model, tok = _make_tiny_llama_and_tokenizer(seed=5)
    compress(model, CompressionSpec(["model.layers.1.mlp.*_proj"], bond_dim=4, factors=2))

    eval_texts = ["o modelo comprime pesos em redes tensoriais para português"]
    sabotaged_train = [
        "o modelo comprime texto simples aberto em português",
        eval_texts[0],
    ]
    with pytest.raises(DataLeakageError, match="Sobreposição"):
        heal_model(
            model,
            tok,
            sabotaged_train,
            eval_texts,
            budget=HealBudget(tokens=64, seq_len=8, lr=1e-2, max_minutes=2.0),
            dataset_revision="test-rev",
            eval_context=8,
            eval_stride=4,
            device="cpu",
        )


def test_heal_reduces_perplexity_and_trains_only_mpo_cores():
    model, tok = _make_tiny_llama_and_tokenizer(seed=7)
    compress(
        model,
        CompressionSpec(
            ["model.layers.0.mlp.*_proj", "model.layers.1.mlp.*_proj"],
            bond_dim=4,
            factors=2,
        ),
    )

    # Disjoint train and eval sentences sharing the same patterned vocabulary/structure
    train_texts = [
        "o modelo comprime pesos em redes tensoriais para português claro " * 3,
        "o modelo comprime pesos em redes tensoriais para português leve " * 3,
        "o modelo comprime pesos em redes tensoriais para português simples " * 3,
        "o modelo comprime pesos em redes tensoriais para português aberto " * 3,
    ]
    eval_texts = [
        "o modelo comprime pesos em redes tensoriais para português rápido " * 3,
    ]

    embed_before = model.model.embed_tokens.weight.detach().clone()
    attn_before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    mpo_layer = model.get_submodule("model.layers.1.mlp.up_proj")
    assert isinstance(mpo_layer, MPOLinear)
    core_before = mpo_layer.cores[0].detach().clone()

    budget = HealBudget(
        tokens=600,
        seq_len=16,
        lr=5e-2,
        max_minutes=5.0,
        grad_accum_steps=2,
        gradient_checkpointing=True,
        seed=1234,
    )
    report = heal_model(
        model,
        tok,
        train_texts,
        eval_texts,
        budget=budget,
        dataset_revision="test-wiki-rev",
        eval_context=16,
        eval_stride=8,
        device="cpu",
    )

    assert report.tokens >= budget.tokens
    assert report.seq_len == 16
    assert report.dataset_revision == "test-wiki-rev"
    assert report.perplexity_after < report.perplexity_before, (
        f"expected perplexity to drop: before={report.perplexity_before:.3f}, "
        f"after={report.perplexity_after:.3f}"
    )

    # Non-MPO weights must stay frozen; MPO cores must have updated
    assert torch.equal(model.model.embed_tokens.weight.detach(), embed_before)
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight.detach(), attn_before)
    assert not torch.equal(mpo_layer.cores[0].detach(), core_before)


def test_cli_heal_writes_heal_block_to_result_json_and_handles_exit_codes(tmp_path: Path):
    model, tok = _make_tiny_llama_and_tokenizer(seed=11)
    model_dir = tmp_path / "tiny_model"
    model.save_pretrained(model_dir, safe_serialization=True)
    tok.save_pretrained(model_dir)

    cfg_data: dict[str, Any] = {
        "schema_version": 1,
        "name": "tiny-heal-exp",
        "seed": 1234,
        "model": {
            "id": str(model_dir),
            "revision": "main",
            "license": "apache-2.0",
            "dtype": "float32",
        },
        "variants": [
            {"kind": "dense", "label": "dense"},
            {
                "kind": "mpo",
                "label": "mpo-chi4",
                "targets": ["model.layers.1.mlp.*_proj"],
                "bond_dim": 4,
                "factors": 2,
                "heal": "short",
                "quantize_remaining": "none",
            },
        ],
        "evaluation": {
            "perplexity": {
                "dataset": "local/mock",
                "config": None,
                "revision": "local-rev",
                "split_rule": "hash(title) % 10 == 0",
                "max_tokens": 40,
                "context": 16,
                "stride": 8,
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
        "heal": [
            {
                "id": "short",
                "tokens": 300,
                "seq_len": 16,
                "lr": 5.0e-2,
                "max_minutes": 5,
            }
        ],
        "resources": {
            "min_free_ram_mb": 0,
            "min_free_vram_mb": 0,
        },
    }
    cfg_path = tmp_path / "heal.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    # Config errors -> exit code 2
    assert main(["heal", str(cfg_path), "--variant", "dense", "--heal", "short"]) == 2
    assert main(["heal", str(cfg_path), "--variant", "mpo-chi4", "--heal", "missing"]) == 2

    # Memory floor exceeded -> exit code 3
    oom_cfg = dict(cfg_data, resources={"min_free_ram_mb": 999_999_999, "min_free_vram_mb": 0})
    oom_path = tmp_path / "oom.yaml"
    oom_path.write_text(yaml.safe_dump(oom_cfg, sort_keys=False), encoding="utf-8")
    assert main(["heal", str(oom_path), "--variant", "mpo-chi4", "--heal", "short", "--device", "cpu"]) == 3

    # End-to-end _cmd_heal writing result JSON and healed checkpoint
    results_dir = tmp_path / "results"
    out_ckpt = tmp_path / "healed_ckpt"
    ns = argparse.Namespace(
        config=str(cfg_path),
        variant="mpo-chi4",
        heal="short",
        results_dir=str(results_dir),
        checkpoint=None,
        out=str(out_ckpt),
        pilot=True,
        device="cpu",
    )
    rc = _cmd_heal(
        ns,
        train_text_provider=lambda _: [
            "o modelo comprime pesos em redes tensoriais para português claro " * 3,
            "o modelo comprime pesos em redes tensoriais para português leve " * 3,
        ],
        eval_text_provider=lambda _: [
            "o modelo comprime pesos em redes tensoriais para português rápido " * 3,
        ],
    )
    assert rc == 0
    assert (out_ckpt / "tnllm.json").is_file()
    saved = read_result(results_dir / "tiny-heal-exp" / "mpo-chi4.json")
    assert saved["heal"] is not None
    assert saved["heal"]["dataset_revision"] == "local-rev"
    assert saved["heal"]["perplexity_after"] < saved["heal"]["perplexity_before"]
