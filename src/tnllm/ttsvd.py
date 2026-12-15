"""Decompose linear weights into matrix product operator (MPO) cores."""

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor
from torch.nn.functional import pad

from tnllm.factorize import factorize


def decompose(
    weight: Tensor, bond_dim: int | None = None, *, factors: int = 3
) -> tuple[Tensor, ...]:
    """Apply TT-SVD to a weight of shape (out_features, in_features).

    Zero-pad the bottom rows and right columns as needed. Each core has shape
    (left_bond, out_factor, in_factor, right_bond), with unit boundary bonds.
    A bond_dim of None keeps the full rank at each SVD. The detached cores
    retain the weight's dtype and device; fp16 and bf16 use fp32 for the SVD.
    """
    if weight.ndim != 2 or weight.numel() == 0 or weight.layout != torch.strided:
        raise ValueError("weight must be a nonempty dense matrix")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("weight must use float16, bfloat16, float32, or float64")
    if bond_dim is not None and bond_dim < 1:
        raise ValueError("bond_dim must be positive")

    out_features, in_features = weight.shape
    out_factors = factorize(out_features, factors)
    in_factors = factorize(in_features, factors)
    paired_factors = tuple(zip(out_factors, in_factors, strict=True))

    remainder = weight.detach()
    pad_out = prod(out_factors) - out_features
    pad_in = prod(in_factors) - in_features
    if pad_out or pad_in:
        remainder = pad(remainder, (0, pad_in, 0, pad_out))
    interleaved_axes = tuple(axis for i in range(factors) for axis in (i, i + factors))
    remainder = remainder.reshape(out_factors + in_factors).permute(interleaved_axes)
    if factors > 1 and weight.dtype in (torch.float16, torch.bfloat16):
        remainder = remainder.float()

    cores = []
    left_bond = 1
    for out_factor, in_factor in paired_factors[:-1]:
        unfolding = remainder.reshape(left_bond * out_factor * in_factor, -1)
        left, values, right = torch.linalg.svd(unfolding, full_matrices=False)
        right_bond = values.numel() if bond_dim is None else min(values.numel(), bond_dim)
        core = left[:, :right_bond].reshape(left_bond, out_factor, in_factor, right_bond)
        # Own a compact copy rather than retaining the full singular-vector storage.
        cores.append(core.to(dtype=weight.dtype, copy=True, memory_format=torch.contiguous_format))
        remainder = values[:right_bond, None] * right[:right_bond]
        left_bond = right_bond
        del unfolding, left, values, right, core

    out_factor, in_factor = paired_factors[-1]
    last_core = remainder.reshape(left_bond, out_factor, in_factor, 1)
    cores.append(last_core.to(dtype=weight.dtype, copy=True, memory_format=torch.contiguous_format))
    return tuple(cores)


def reconstruct(
    cores: Sequence[Tensor], shape: tuple[int, int] | None = None
) -> Tensor:
    """Materialize weights for testing or measurement, optionally cropping padding."""
    if not cores:
        raise ValueError("at least one MPO core is required")

    left_bond = 1
    for core in cores:
        if core.ndim != 4 or core.numel() == 0 or core.shape[0] != left_bond:
            raise ValueError("MPO cores must be nonempty 4D tensors with matching bonds")
        left_bond = core.shape[-1]
    if left_bond != 1:
        raise ValueError("the last MPO bond must have size one")

    out_features = prod(core.shape[1] for core in cores)
    in_features = prod(core.shape[2] for core in cores)
    if shape is not None and not (0 < shape[0] <= out_features and 0 < shape[1] <= in_features):
        raise ValueError("target shape must fit within the padded matrix")

    merged = cores[0].squeeze(0)
    for core in cores[1:]:
        merged = torch.tensordot(merged, core, dims=([-1], [0]))
    merged = merged.squeeze(-1)
    grouped_axes = tuple(range(0, merged.ndim, 2)) + tuple(range(1, merged.ndim, 2))
    weight = merged.permute(grouped_axes).reshape(out_features, in_features)
    return weight if shape is None else weight[: shape[0], : shape[1]]
