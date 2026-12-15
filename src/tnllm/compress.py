"""Apply MPO compression to selected dense projections in a model."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from math import prod
import sys

import torch
from torch import nn

from tnllm.factorize import factorize
from tnllm.mpo_linear import MPOLinear
from tnllm.resources import MIB, InsufficientMemoryError, require_memory


@dataclass(frozen=True)
class CompressionSpec:
    """Per-model selection, bond limits and minimum free memory (in MiB).

    Target patterns match full module names and are case-sensitive. An exact
    bond override wins; otherwise the first matching bond pattern wins.
    """

    targets: Sequence[str]
    bond_dim: int | Mapping[str, int]
    factors: int = 3
    min_free_ram_mb: int = 0
    min_free_vram_mb: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.targets, str) or not self.targets or any(
            not isinstance(pattern, str) or not pattern for pattern in self.targets
        ):
            raise ValueError("targets must contain one or more module name patterns")
        limits = self.bond_dim.values() if isinstance(self.bond_dim, Mapping) else (self.bond_dim,)
        if not limits or any(type(limit) is not int or limit < 1 for limit in limits):
            raise ValueError("bond dimensions must be positive integers")
        if type(self.factors) is not int or self.factors < 1:
            raise ValueError("factors must be a positive integer")
        floors = (self.min_free_ram_mb, self.min_free_vram_mb)
        if any(type(value) is not int or value < 0 for value in floors):
            raise ValueError("memory floors must be nonnegative integers")

    def bond_for(self, name: str) -> int:
        if isinstance(self.bond_dim, int):
            return self.bond_dim
        if name in self.bond_dim:
            return self.bond_dim[name]
        for pattern, limit in self.bond_dim.items():
            if fnmatchcase(name, pattern):
                return limit
        raise ValueError(f"missing bond dimension for module {name!r}")


def weight_bytes(model: nn.Module) -> int:
    """Count persistent tensor bytes, storing exact tied tensor aliases once."""
    total = 0
    seen = set()
    for tensor in model.state_dict().values():
        if not isinstance(tensor, torch.Tensor) or not tensor.numel():
            continue
        key = (tensor.device, tensor.dtype, tensor.data_ptr(), tensor.shape, tensor.stride())
        if key not in seen:
            seen.add(key)
            total += tensor.numel() * tensor.element_size()
    return total


def _parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _layer_workspace_bytes(
    layer: nn.Linear, out_factors: tuple[int, ...], in_factors: tuple[int, ...], bond_dim: int
) -> int:
    """Estimate TT-SVD tensor allocations, excluding backend-specific workspace."""
    element_bytes = layer.weight.element_size()
    svd_element_bytes = max(element_bytes, 4)
    remaining = prod(out_factors) * prod(in_factors)
    peak_unfolding = remaining
    left_bond = 1
    core_elements = 0
    for out_factor, in_factor in zip(out_factors[:-1], in_factors[:-1], strict=True):
        mode = out_factor * in_factor
        remaining //= mode
        rows = left_bond * mode
        right_bond = min(rows, remaining, bond_dim)
        peak_unfolding = max(peak_unfolding, rows * remaining)
        core_elements += rows * right_bond
        left_bond = right_bond
    core_elements += left_bond * remaining
    bias_elements = layer.bias.numel() if layer.bias is not None else 0
    # Allow for the unfolding, singular vectors, remainder, and layout copies.
    svd_bytes = 5 * peak_unfolding * svd_element_bytes
    replacement_bytes = (2 * core_elements + bias_elements) * element_bytes
    return svd_bytes + replacement_bytes


def compress(
    model: nn.Module | Callable[[], nn.Module], spec: CompressionSpec
) -> nn.Module:
    """Replace selected projections and attach a JSON-ready compression_report.

    A model factory is called only after checking the configured memory floors.
    Decompose one layer at a time on its current device. Install replacements
    only after all decompositions succeed, so a failed layer permits a retry.
    """
    min_ram = spec.min_free_ram_mb * MIB
    min_vram = spec.min_free_vram_mb * MIB
    require_memory(ram_bytes=min_ram, vram_bytes=min_vram)
    if not isinstance(model, nn.Module):
        try:
            model = model()
        except torch.OutOfMemoryError as error:
            raise InsufficientMemoryError("Memória insuficiente ao carregar o modelo.") from error

    get_output = getattr(model, "get_output_embeddings", None)
    output_head = get_output() if callable(get_output) else None
    targets = [
        (name, spec.bond_for(name))
        for name, module in model.named_modules()
        if name
        and type(module) is nn.Linear
        and any(fnmatchcase(name, pattern) for pattern in spec.targets)
        and (module is not output_head or name in spec.targets)
    ]
    if not targets:
        raise ValueError("no dense linear modules match the compression targets")

    params_before = _parameter_count(model)
    bytes_before = weight_bytes(model)
    replacements = []
    per_layer = []
    for name, bond_dim in targets:
        dense = model.get_submodule(name)
        in_factors = factorize(dense.in_features, spec.factors)
        out_factors = factorize(dense.out_features, spec.factors)
        workspace = _layer_workspace_bytes(dense, out_factors, in_factors, bond_dim)
        device = dense.weight.device
        if device.type == "cuda":
            require_memory(ram_bytes=min_ram, vram_bytes=max(min_vram, workspace), device=device)
        else:
            require_memory(ram_bytes=max(min_ram, workspace))
        try:
            mpo = MPOLinear.from_linear(dense, bond_dim, factors=spec.factors)
        except torch.OutOfMemoryError as error:
            raise InsufficientMemoryError(f"Memória insuficiente ao comprimir {name}.") from error
        replacements.append((name, mpo))
        per_layer.append({
            "name": name,
            "before": _parameter_count(dense),
            "after": _parameter_count(mpo),
            "weight_bytes_before": weight_bytes(dense),
            "weight_bytes_after": weight_bytes(mpo),
            "bond_dim": bond_dim,
            "bond_dims": [core.shape[-1] for core in mpo.cores[:-1]],
            "padding": [
                prod(mpo.in_factors) - mpo.in_features,
                prod(mpo.out_factors) - mpo.out_features,
            ],
        })

    for name, mpo in replacements:
        model.set_submodule(name, mpo, strict=True)

    bytes_after = weight_bytes(model)
    model.compression_report = {
        "params_total_before": params_before,
        "params_total": _parameter_count(model),
        "params_compressed_layers_before": sum(layer["before"] for layer in per_layer),
        "params_compressed_layers_after": sum(layer["after"] for layer in per_layer),
        "weight_bytes_before": bytes_before,
        "weight_bytes": bytes_after,
        "compression_ratio_vs_dense": bytes_before / bytes_after,
        "per_layer": per_layer,
    }
    return model


def compress_for_cli(
    model: nn.Module | Callable[[], nn.Module], spec: CompressionSpec
) -> nn.Module:
    """Use the CLI resource-error exit status at the process boundary."""
    try:
        return compress(model, spec)
    except InsufficientMemoryError as error:
        print(error, file=sys.stderr)
        raise SystemExit(error.exit_code) from None
