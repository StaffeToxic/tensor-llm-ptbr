"""bitsandbytes LLM.int8 and 4-bit NF4 quantization baselines."""

from __future__ import annotations

from collections.abc import Sequence
from fnmatch import fnmatchcase
from typing import Literal

import bitsandbytes as bnb
import torch
from torch import nn
from transformers import BitsAndBytesConfig

from tnllm.compress import weight_bytes
from tnllm.resources import MIB, InsufficientMemoryError, require_memory


QuantKind = Literal["int8", "nf4"]
VALID_QUANT_KINDS = frozenset({"int8", "nf4"})


def _parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def bnb_config(
    kind: QuantKind,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    double_quant: bool = True,
) -> BitsAndBytesConfig:
    """Build a transformers BitsAndBytesConfig for LLM.int8 or 4-bit NF4."""
    if kind not in VALID_QUANT_KINDS:
        raise ValueError(f"unsupported quantization kind {kind!r}; expected 'int8' or 'nf4'")
    if kind == "int8":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=double_quant,
    )


def _select_linear_targets(
    model: nn.Module,
    targets: Sequence[str] | None,
) -> list[str]:
    get_output = getattr(model, "get_output_embeddings", None)
    output_head = get_output() if callable(get_output) else None

    if targets is not None:
        if isinstance(targets, str) or not targets or any(
            not isinstance(pattern, str) or not pattern for pattern in targets
        ):
            raise ValueError("targets must contain one or more module name patterns")

    selected: list[str] = []
    for name, module in model.named_modules():
        if not name or type(module) is not nn.Linear:
            continue
        if targets is None:
            if module is output_head:
                continue
            selected.append(name)
        else:
            if any(fnmatchcase(name, pattern) for pattern in targets) and (
                module is not output_head or name in targets
            ):
                selected.append(name)
    return selected


def _quantize_linear(
    dense: nn.Linear,
    kind: QuantKind,
    *,
    compute_dtype: torch.dtype,
    double_quant: bool,
    device: torch.device,
) -> nn.Module:
    has_bias = dense.bias is not None
    if kind == "int8":
        q_layer: nn.Module = bnb.nn.Linear8bitLt(
            dense.in_features,
            dense.out_features,
            bias=has_bias,
            has_fp16_weights=False,
        )
        state = {
            "weight": dense.weight.detach().to(device="cpu", dtype=torch.float16),
        }
        if has_bias:
            state["bias"] = dense.bias.detach().to(device="cpu", dtype=torch.float16)
        q_layer.load_state_dict(state)
    else:
        q_layer = bnb.nn.Linear4bit(
            dense.in_features,
            dense.out_features,
            bias=has_bias,
            compute_dtype=compute_dtype,
            quant_type="nf4",
            compress_statistics=double_quant,
        )
        state = {
            "weight": dense.weight.detach().to(device="cpu", dtype=compute_dtype),
        }
        if has_bias:
            state["bias"] = dense.bias.detach().to(device="cpu", dtype=compute_dtype)
        q_layer.load_state_dict(state)

    try:
        return q_layer.to(device)
    except torch.OutOfMemoryError as error:
        raise InsufficientMemoryError(
            f"Memória insuficiente ao quantizar camada ({kind})."
        ) from error


def quantize_model(
    model: nn.Module,
    kind: QuantKind,
    *,
    targets: Sequence[str] | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    double_quant: bool = True,
    device: torch.device | str = "cuda",
    min_free_ram_mb: int = 0,
    min_free_vram_mb: int = 0,
) -> nn.Module:
    """Quantize dense nn.Linear layers to bitsandbytes int8 or NF4 on CUDA.

    Weight bytes are measured with ``tnllm.compress.weight_bytes``, the same
    accounting function used for MPO checkpoints.
    """
    if kind not in VALID_QUANT_KINDS:
        raise ValueError(f"unsupported quantization kind {kind!r}; expected 'int8' or 'nf4'")

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"bitsandbytes {kind} quantization requires a CUDA device, got {dev!s} "
            f"(cuda_available={torch.cuda.is_available()})"
        )

    require_memory(
        ram_bytes=min_free_ram_mb * MIB,
        vram_bytes=min_free_vram_mb * MIB,
        device=dev,
    )

    layer_names = _select_linear_targets(model, targets)
    if not layer_names:
        raise ValueError("no dense linear modules match the quantization targets")

    params_before = _parameter_count(model)
    bytes_before = weight_bytes(model)

    per_layer: list[dict[str, object]] = []
    for name in layer_names:
        dense = model.get_submodule(name)
        assert isinstance(dense, nn.Linear)
        layer_params_before = _parameter_count(dense)
        layer_bytes_before = weight_bytes(dense)

        q_layer = _quantize_linear(
            dense,
            kind,
            compute_dtype=compute_dtype,
            double_quant=double_quant,
            device=dev,
        )
        model.set_submodule(name, q_layer, strict=True)

        per_layer.append(
            {
                "name": name,
                "before": layer_params_before,
                "after": _parameter_count(q_layer),
                "weight_bytes_before": layer_bytes_before,
                "weight_bytes_after": weight_bytes(q_layer),
                "bond_dim": 0,
                "padding": [0, 0],
            }
        )

    # Align remaining non-quantized modules (embeddings, norms, lm_head) on CUDA
    # while preserving exact tied-weight aliasing (e.g. embed_tokens <-> lm_head).
    target_dtype = torch.float16 if kind == "int8" else compute_dtype
    converted_params: dict[int, nn.Parameter] = {}
    for module in model.modules():
        if isinstance(module, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
            continue
        for param_name, param in list(module._parameters.items()):
            if param is not None:
                pid = id(param)
                if pid not in converted_params:
                    converted_params[pid] = nn.Parameter(
                        param.detach().to(device=dev, dtype=target_dtype),
                        requires_grad=param.requires_grad,
                    )
                module._parameters[param_name] = converted_params[pid]
        for buf_name, buf in list(module._buffers.items()):
            if buf is not None:
                if buf.is_floating_point():
                    module._buffers[buf_name] = buf.to(device=dev, dtype=target_dtype)
                else:
                    module._buffers[buf_name] = buf.to(device=dev)

    bytes_after = weight_bytes(model)
    model.compression_report = {
        "method": kind,
        "params_total_before": params_before,
        "params_total": _parameter_count(model),
        "params_compressed_layers_before": sum(int(layer["before"]) for layer in per_layer),
        "params_compressed_layers_after": sum(int(layer["after"]) for layer in per_layer),
        "weight_bytes_before": bytes_before,
        "weight_bytes": bytes_after,
        "compression_ratio_vs_dense": bytes_before / bytes_after,
        "per_layer": per_layer,
    }
    return model


def quantize_int8(
    model: nn.Module,
    *,
    targets: Sequence[str] | None = None,
    device: torch.device | str = "cuda",
    min_free_ram_mb: int = 0,
    min_free_vram_mb: int = 0,
) -> nn.Module:
    """Quantize dense linear layers using bitsandbytes LLM.int8."""
    return quantize_model(
        model,
        "int8",
        targets=targets,
        device=device,
        min_free_ram_mb=min_free_ram_mb,
        min_free_vram_mb=min_free_vram_mb,
    )


def quantize_nf4(
    model: nn.Module,
    *,
    targets: Sequence[str] | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    double_quant: bool = True,
    device: torch.device | str = "cuda",
    min_free_ram_mb: int = 0,
    min_free_vram_mb: int = 0,
) -> nn.Module:
    """Quantize dense linear layers using bitsandbytes 4-bit NF4."""
    return quantize_model(
        model,
        "nf4",
        targets=targets,
        compute_dtype=compute_dtype,
        double_quant=double_quant,
        device=device,
        min_free_ram_mb=min_free_ram_mb,
        min_free_vram_mb=min_free_vram_mb,
    )
