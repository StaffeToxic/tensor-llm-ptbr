import pytest
import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from tnllm import resources
from tnllm.compress import CompressionSpec, compress, compress_for_cli, weight_bytes
from tnllm.mpo_linear import MPOLinear
from tnllm.resources import MIB, InsufficientMemoryError


@pytest.fixture
def llama():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=23,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        model = LlamaForCausalLM(config).eval()
    return model


def test_compress_selects_layers_and_counts_checkpoint_bytes(llama):
    llama.register_buffer("persistent_test", torch.zeros(3, dtype=torch.int16))
    llama.register_buffer("scratch_test", torch.zeros(200), persistent=False)
    original_params = sum(p.numel() for p in llama.parameters())
    original_bytes = original_params * 4 + 3 * 2
    assert weight_bytes(llama) == original_bytes
    assert llama.lm_head.weight is llama.model.embed_tokens.weight
    head = llama.lm_head
    untouched_gate = llama.model.layers[0].mlp.gate_proj
    spec = CompressionSpec(
        targets=["model.layers.[01].mlp.up_proj", "lm_*", "model.embed_*"],
        bond_dim={"*": 1, "model.layers.0.mlp.up_proj": 2},
    )

    assert compress(llama, spec) is llama
    assert all(isinstance(layer.mlp.up_proj, MPOLinear) for layer in llama.model.layers)
    assert llama.lm_head is head
    assert llama.lm_head.weight is llama.model.embed_tokens.weight
    assert llama.model.layers[0].mlp.gate_proj is untouched_gate
    assert not llama.model.layers[0].mlp.up_proj.training
    report = llama.compression_report
    assert [row["name"] for row in report["per_layer"]] == [
        "model.layers.0.mlp.up_proj",
        "model.layers.1.mlp.up_proj",
    ]
    assert [row["bond_dim"] for row in report["per_layer"]] == [2, 1]
    assert [row["bond_dims"] for row in report["per_layer"]] == [[2, 2], [1, 1]]
    for row, expected_params in zip(report["per_layer"], (64, 26), strict=True):
        assert row["padding"] == [0, 1]
        assert row["before"] == 23 * 16
        assert row["after"] == expected_params
        assert row["weight_bytes_before"] == 23 * 16 * 4
        assert row["weight_bytes_after"] == expected_params * 4
    expected_params = original_params - 2 * 23 * 16 + 64 + 26
    assert report["params_total_before"] == original_params
    assert report["params_total"] == expected_params
    assert report["params_compressed_layers_before"] == 2 * 23 * 16
    assert report["params_compressed_layers_after"] == 64 + 26
    assert report["weight_bytes_before"] == original_bytes
    assert report["weight_bytes"] == weight_bytes(llama) == expected_params * 4 + 6
    assert report["compression_ratio_vs_dense"] == original_bytes / report["weight_bytes"]
    with torch.no_grad():
        assert llama(torch.tensor([[1, 4, 9]])).logits.shape == (1, 3, 32)


def test_full_rank_compression_preserves_llama_logits(llama):
    inputs = torch.tensor([[1, 8, 3]])
    with torch.no_grad():
        expected = llama(inputs).logits
        compress(llama, CompressionSpec(["model.layers.1.mlp.up_proj"], bond_dim=128))
        actual = llama(inputs).logits
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("missing_resource", ["RAM", "VRAM"])
def test_insufficient_memory_exits_before_loading(monkeypatch, capsys, missing_resource):
    monkeypatch.setattr(resources, "free_ram_bytes", lambda: 0 if missing_resource == "RAM" else MIB)
    monkeypatch.setattr(resources, "free_vram_bytes", lambda device=None: None)

    def load_model():
        pytest.fail("The model was loaded before checking memory")

    spec = CompressionSpec(["*"], bond_dim=2, min_free_ram_mb=1, min_free_vram_mb=1)
    with pytest.raises(SystemExit) as error:
        compress_for_cli(load_model, spec)

    assert error.value.code == 3
    assert f"{missing_resource} insuficiente" in capsys.readouterr().err


def test_workspace_check_preserves_model_when_a_later_layer_cannot_fit(llama, monkeypatch):
    original = [layer.mlp.up_proj for layer in llama.model.layers]
    available = iter([MIB, 0])
    monkeypatch.setattr(resources, "free_ram_bytes", lambda: next(available))
    spec = CompressionSpec(["model.layers.*.mlp.up_proj"], bond_dim=2)

    with pytest.raises(InsufficientMemoryError, match="RAM insuficiente"):
        compress(llama, spec)

    assert [layer.mlp.up_proj for layer in llama.model.layers] == original
    assert all(isinstance(layer, nn.Linear) for layer in original)
    assert not hasattr(llama, "compression_report")
