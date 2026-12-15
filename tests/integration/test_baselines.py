"""Integration tests for bitsandbytes (int8/NF4) and budget-matched flat SVD baselines."""

from __future__ import annotations

import copy

import bitsandbytes as bnb
import pytest
import torch
from torch import nn
from transformers import BitsAndBytesConfig, LlamaConfig, LlamaForCausalLM

from tnllm.baselines.quant_bnb import (
    bnb_config,
    quantize_int8,
    quantize_model,
    quantize_nf4,
)
from tnllm.baselines.svd_flat import SVDLinear, compress_svd_flat
from tnllm.compress import CompressionSpec, compress, weight_bytes
from tnllm.mpo_linear import MPOLinear


def _make_tiny_llama(seed: int = 123, dtype: torch.dtype = torch.float32) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg).to(dtype=dtype)
    model.eval()
    return model


def test_svd_linear_full_rank_reproduces_dense_linear():
    torch.manual_seed(0)
    dense = nn.Linear(32, 48, bias=True)
    svd_layer = SVDLinear.from_linear(dense, rank=32)

    x = torch.randn(4, 32)
    with torch.no_grad():
        expected = dense(x)
        actual = svd_layer(x)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_svd_flat_matches_mpo_weight_bytes_within_two_percent():
    dense = _make_tiny_llama(seed=7, dtype=torch.bfloat16)
    targets = ["model.layers.*.mlp.*_proj"]

    mpo_model = compress(
        copy.deepcopy(dense),
        CompressionSpec(targets=targets, bond_dim=16, factors=3),
    )
    mpo_bytes = weight_bytes(mpo_model)
    assert mpo_bytes == mpo_model.compression_report["weight_bytes"]
    assert mpo_bytes < weight_bytes(dense)

    svd_model = compress_svd_flat(
        copy.deepcopy(dense),
        targets=targets,
        target_weight_bytes=mpo_bytes,
    )
    svd_bytes = weight_bytes(svd_model)

    assert svd_bytes == svd_model.compression_report["weight_bytes"]
    rel_diff = abs(svd_bytes - mpo_bytes) / mpo_bytes
    assert rel_diff <= 0.02, f"SVD bytes {svd_bytes} vs MPO bytes {mpo_bytes} ({rel_diff:.2%})"

    # Every targeted MLP projection is now SVDLinear and forward runs cleanly
    for name in (
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.mlp.gate_proj",
        "model.layers.1.mlp.up_proj",
        "model.layers.1.mlp.down_proj",
    ):
        assert isinstance(svd_model.get_submodule(name), SVDLinear)

    input_ids = torch.randint(0, 128, (1, 6), dtype=torch.long)
    with torch.no_grad():
        out = svd_model(input_ids=input_ids).logits
    assert out.shape == (1, 6, 128)
    assert torch.isfinite(out).all()


def test_svd_flat_rejects_unachievable_byte_budget():
    dense = _make_tiny_llama(seed=9, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cannot match target_weight_bytes"):
        compress_svd_flat(
            dense,
            targets=["model.layers.*.mlp.*_proj"],
            target_weight_bytes=1024,
        )


def test_bnb_config_builders_and_validation():
    cfg8 = bnb_config("int8")
    assert isinstance(cfg8, BitsAndBytesConfig)
    assert cfg8.load_in_8bit is True

    cfg4 = bnb_config("nf4", compute_dtype=torch.bfloat16, double_quant=True)
    assert isinstance(cfg4, BitsAndBytesConfig)
    assert cfg4.load_in_4bit is True
    assert cfg4.bnb_4bit_quant_type == "nf4"
    assert cfg4.bnb_4bit_use_double_quant is True

    with pytest.raises(ValueError, match="unsupported quantization kind"):
        bnb_config("int3")  # type: ignore[arg-type]


def test_quantize_model_rejects_cpu_device():
    dense = _make_tiny_llama(seed=10, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="CUDA"):
        quantize_model(dense, "nf4", device="cpu")


def test_quantize_int8_and_nf4_reduce_weight_bytes_and_run_forward_on_cuda():
    if not torch.cuda.is_available():
        return

    dense = _make_tiny_llama(seed=15, dtype=torch.float16)
    dense_bytes = weight_bytes(dense)

    int8_model = quantize_int8(copy.deepcopy(dense), device="cuda")
    int8_bytes = weight_bytes(int8_model)
    assert int8_bytes == int8_model.compression_report["weight_bytes"]
    assert int8_bytes < dense_bytes
    assert isinstance(int8_model.get_submodule("model.layers.0.mlp.up_proj"), bnb.nn.Linear8bitLt)
    assert type(int8_model.lm_head) is nn.Linear

    nf4_model = quantize_nf4(copy.deepcopy(dense), compute_dtype=torch.bfloat16, device="cuda")
    nf4_bytes = weight_bytes(nf4_model)
    assert nf4_bytes == nf4_model.compression_report["weight_bytes"]
    assert nf4_bytes < int8_bytes < dense_bytes
    assert isinstance(nf4_model.get_submodule("model.layers.0.mlp.up_proj"), bnb.nn.Linear4bit)
    assert type(nf4_model.lm_head) is nn.Linear

    input_ids = torch.randint(0, 128, (1, 6), device="cuda", dtype=torch.long)
    with torch.no_grad():
        out_int8 = int8_model(input_ids=input_ids).logits
        out_nf4 = nf4_model(input_ids=input_ids).logits

    assert out_int8.shape == (1, 6, 128) and torch.isfinite(out_int8).all()
    assert out_nf4.shape == (1, 6, 128) and torch.isfinite(out_nf4).all()


def test_combined_mpo_plus_nf4_remaining_layers_on_cuda():
    if not torch.cuda.is_available():
        return

    dense = _make_tiny_llama(seed=21, dtype=torch.bfloat16)
    mpo_model = compress(
        dense,
        CompressionSpec(targets=["model.layers.*.mlp.*_proj"], bond_dim=16, factors=3),
    )
    mpo_only_bytes = weight_bytes(mpo_model)

    combined = quantize_nf4(mpo_model, compute_dtype=torch.bfloat16, device="cuda")
    combined_bytes = weight_bytes(combined)

    assert combined_bytes < mpo_only_bytes
    assert isinstance(combined.get_submodule("model.layers.0.mlp.up_proj"), MPOLinear)
    assert isinstance(combined.get_submodule("model.layers.0.self_attn.q_proj"), bnb.nn.Linear4bit)

    input_ids = torch.randint(0, 128, (1, 6), device="cuda", dtype=torch.long)
    with torch.no_grad():
        out = combined(input_ids=input_ids).logits
    assert out.shape == (1, 6, 128) and torch.isfinite(out).all()
