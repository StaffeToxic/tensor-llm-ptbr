import json
import socket

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
)

from tnllm.checkpoint import load_compressed, save_compressed
from tnllm.compress import CompressionSpec, compress, weight_bytes
from tnllm.mpo_linear import MPOLinear
from tnllm.resources import MIB, require_memory


TARGET = "model.layers.0.mlp.up_proj"
SOURCE = {"id": "example/tiny-llama", "revision": "test-fixture", "license": "apache-2.0"}


@pytest.fixture
def tiny_checkpoint(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=23,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            tie_word_embeddings=True,
            mlp_bias=True,
            pad_token_id=0,
        )).eval()
    model.generation_config.eos_token_id = None
    model.generation_config.max_new_tokens = 4
    backend = Tokenizer(WordLevel(
        {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "Olá": 4, "mundo": 5},
        unk_token="[UNK]",
    ))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]",
        eos_token="[EOS]", unk_token="[UNK]",
    )
    compress(model, CompressionSpec([TARGET], bond_dim=2))
    path = tmp_path / "checkpoint"
    save_compressed(model, path, tokenizer=tokenizer, source=SOURCE, results_ref="results/tiny.json")
    return model, tokenizer, path


def test_checkpoint_round_trip_offline(tiny_checkpoint, monkeypatch):
    model, tokenizer, path = tiny_checkpoint
    inputs = tokenizer("Olá mundo", return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        expected_tokens = model.generate(**inputs)
        expected_logits = model(**inputs).logits

    def forbidden(*args, **kwargs):
        pytest.fail("Loading the checkpoint must not access the network or dense pretrained weights")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", forbidden)
    restored = load_compressed(path)
    restored_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    restored_inputs = restored_tokenizer(
        "Olá mundo", return_tensors="pt", return_token_type_ids=False
    )
    assert torch.equal(restored_inputs.input_ids, inputs.input_ids)
    assert isinstance(restored.get_submodule(TARGET), MPOLinear)
    assert restored.lm_head.weight is restored.model.embed_tokens.weight
    assert restored.generation_config.max_new_tokens == 4
    original_state = model.state_dict()
    restored_state = restored.state_dict()
    assert original_state.keys() == restored_state.keys()
    for name, tensor in original_state.items():
        torch.testing.assert_close(restored_state[name], tensor, rtol=0, atol=0)
    with torch.no_grad():
        assert torch.equal(restored.generate(**restored_inputs), expected_tokens)
        torch.testing.assert_close(
            restored(**restored_inputs).logits, expected_logits, rtol=0, atol=1e-7
        )


def test_checkpoint_layout_and_payload(tiny_checkpoint):
    model, _, path = tiny_checkpoint
    assert (path / "config.json").is_file()
    assert (path / "tokenizer.json").is_file()
    metadata = json.loads((path / "tnllm.json").read_text(encoding="utf-8"))
    assert metadata["format_version"] == 1
    assert metadata["tnllm_version"]
    assert metadata["source"] == SOURCE
    assert metadata["results_ref"] == "results/tiny.json"
    assert metadata["modules"] == {TARGET: {
        "in_features": 16, "out_features": 23,
        "in_factors": [2, 2, 4], "out_factors": [2, 3, 4],
        "padding": {"in": 0, "out": 1}, "bond_dims": [2, 2],
        "bias": True, "dtype": "float32",
    }}
    dense = load_file(path / "model.safetensors")
    cores = load_file(path / "mpo_cores.safetensors")
    assert set(cores) == {f"{TARGET}.core.{index}" for index in range(3)}
    assert not any(name.startswith(f"{TARGET}.cores.") for name in dense)
    assert f"{TARGET}.weight" not in dense
    assert f"{TARGET}.bias" in dense
    assert sum(t.numel() * t.element_size() for t in (*dense.values(), *cores.values())) == weight_bytes(model)


def test_checkpoint_rejects_missing_core(tiny_checkpoint):
    _, _, path = tiny_checkpoint
    core_path = path / "mpo_cores.safetensors"
    cores = {name: tensor.clone() for name, tensor in load_file(core_path).items()}
    cores.pop(f"{TARGET}.core.1")
    save_file(cores, core_path)

    with pytest.raises(ValueError, match="missing MPO tensor"):
        load_compressed(path)


@pytest.mark.slow
def test_tucano_160m_checkpoint_generates_text(tmp_path):
    model_id = "TucanoBR/Tucano-160m"
    revision = "6331cbef9933c05d8d0c8ae5ee23ed2570f06571"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    require_memory(ram_bytes=1200 * MIB, vram_bytes=2000 * MIB if device != "cpu" else 0)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, use_safetensors=True,
        device_map={"": device},
    )
    compress(model, CompressionSpec(["model.layers.11.mlp.up_proj"], bond_dim=8))
    checkpoint = tmp_path / "tucano"
    save_compressed(model, checkpoint, tokenizer=tokenizer, source={
        "id": model_id, "revision": revision, "license": "apache-2.0",
    })
    del model
    restored = load_compressed(checkpoint, device=device)
    local_tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    inputs = local_tokenizer(
        "A capital do Brasil é", return_tensors="pt", return_token_type_ids=False
    ).to(device)
    with torch.no_grad():
        tokens = restored.generate(**inputs, do_sample=False, min_new_tokens=4, max_new_tokens=8)
    continuation = tokens[0, inputs.input_ids.shape[1]:]
    assert continuation.numel() >= 4
    assert local_tokenizer.decode(continuation, skip_special_tokens=True).strip()
