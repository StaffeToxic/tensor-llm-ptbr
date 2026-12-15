"""Flat low-rank SVD baseline matched to an MPO byte budget."""

from __future__ import annotations

from collections.abc import Sequence
from fnmatch import fnmatchcase

import torch
from torch import nn
from torch.nn import functional as F

from tnllm.compress import weight_bytes
from tnllm.resources import MIB, InsufficientMemoryError, require_memory


DEFAULT_BYTE_TOLERANCE = 0.02


def _parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class SVDLinear(nn.Module):
    """Low-rank factored linear layer y = x @ V^T @ U^T + b without dense materialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive integers")
        max_rank = min(in_features, out_features)
        if type(rank) is not int or rank < 1 or rank > max_rank:
            raise ValueError(f"rank must be an integer in [1, {max_rank}], got {rank}")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        factory_kwargs = {"device": device, "dtype": dtype}
        self.v = nn.Parameter(torch.empty((rank, in_features), **factory_kwargs))
        self.u = nn.Parameter(torch.empty((out_features, rank), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), **factory_kwargs))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, rank: int) -> SVDLinear:
        """Build a rank-r SVDLinear approximation from a dense nn.Linear layer."""
        weight = linear.weight.detach()
        max_rank = min(linear.in_features, linear.out_features)
        if type(rank) is not int or rank < 1 or rank > max_rank:
            raise ValueError(f"rank must be an integer in [1, {max_rank}], got {rank}")

        u_mat, singular_values, vh_mat = torch.linalg.svd(weight.float(), full_matrices=False)
        sqrt_s = torch.sqrt(singular_values[:rank])
        u_factor = (u_mat[:, :rank] * sqrt_s.unsqueeze(0)).to(
            device=weight.device, dtype=weight.dtype
        )
        v_factor = (sqrt_s.unsqueeze(1) * vh_mat[:rank, :]).to(
            device=weight.device, dtype=weight.dtype
        )

        layer = cls(
            linear.in_features,
            linear.out_features,
            rank,
            bias=linear.bias is not None,
            device=weight.device,
            dtype=weight.dtype,
        )
        with torch.no_grad():
            layer.u.copy_(u_factor)
            layer.v.copy_(v_factor)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias.detach())
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.linear(x, self.v)
        return F.linear(hidden, self.u, self.bias)


def _layer_svd_weight_bytes(out_features: int, in_features: int, rank: int, elem_bytes: int) -> int:
    return rank * (out_features + in_features) * elem_bytes


def choose_ranks_for_budget(
    layer_shapes: Sequence[tuple[int, int, int]],
    target_weight_bytes: int,
    untouched_bytes: int,
    *,
    tolerance: float = DEFAULT_BYTE_TOLERANCE,
) -> list[int]:
    """Choose per-layer SVD ranks so total model weight bytes match target_weight_bytes ± tolerance.

    Parameters
    ----------
    layer_shapes:
        Sequence of ``(out_features, in_features, element_size_bytes)`` for each
        targeted linear layer.
    target_weight_bytes:
        Desired total ``weight_bytes(model)`` (e.g., from an MPO-compressed model).
    untouched_bytes:
        Persistent bytes of all non-targeted layers plus biases of targeted layers.
    tolerance:
        Maximum allowed relative byte deviation (default 0.02 = ±2%).
    """
    if not layer_shapes:
        raise ValueError("layer_shapes must not be empty")
    if target_weight_bytes <= 0:
        raise ValueError(f"target_weight_bytes must be > 0, got {target_weight_bytes}")
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")

    max_ranks = [min(out_f, in_f) for out_f, in_f, _ in layer_shapes]
    step_bytes = [(out_f + in_f) * elem_b for out_f, in_f, elem_b in layer_shapes]

    min_possible = untouched_bytes + sum(step_bytes)
    max_possible = untouched_bytes + sum(r * s for r, s in zip(max_ranks, step_bytes, strict=True))

    def _total_bytes(ranks: Sequence[int]) -> int:
        return untouched_bytes + sum(r * s for r, s in zip(ranks, step_bytes, strict=True))

    # Proportional binary search over alpha in [0, 1]
    lo, hi = 0.0, 1.0
    best_ranks = [1] * len(layer_shapes)
    best_err = abs(_total_bytes(best_ranks) - target_weight_bytes)

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cand = [max(1, min(mx, int(round(mid * mx)))) for mx in max_ranks]
        total = _total_bytes(cand)
        err = abs(total - target_weight_bytes)
        if err < best_err:
            best_err = err
            best_ranks = cand
        if total < target_weight_bytes:
            lo = mid
        else:
            hi = mid

    # Coordinate refinement (+/-1 rank) to get as close as possible to target_weight_bytes
    ranks = list(best_ranks)
    current_total = _total_bytes(ranks)
    for _ in range(len(ranks) * 4):
        diff = target_weight_bytes - current_total
        if diff == 0:
            break
        improved = False
        best_idx = -1
        best_delta = 0
        best_new_err = abs(diff)

        for idx, (r, mx, step) in enumerate(zip(ranks, max_ranks, step_bytes, strict=True)):
            if diff > 0 and r < mx:
                new_err = abs(diff - step)
                if new_err < best_new_err:
                    best_new_err = new_err
                    best_idx = idx
                    best_delta = 1
            elif diff < 0 and r > 1:
                new_err = abs(diff + step)
                if new_err < best_new_err:
                    best_new_err = new_err
                    best_idx = idx
                    best_delta = -1

        if best_idx >= 0:
            ranks[best_idx] += best_delta
            current_total += best_delta * step_bytes[best_idx]
            improved = True
        if not improved:
            break

    rel_err = abs(current_total - target_weight_bytes) / target_weight_bytes
    if rel_err > tolerance:
        raise ValueError(
            f"cannot match target_weight_bytes={target_weight_bytes} within ±{tolerance:.1%}: "
            f"closest achievable is {current_total} bytes (error {rel_err:.2%}; "
            f"achievable range [{min_possible}, {max_possible}])"
        )
    return ranks


def compress_svd_flat(
    model: nn.Module,
    targets: Sequence[str],
    *,
    target_weight_bytes: int | None = None,
    rank: int | None = None,
    tolerance: float = DEFAULT_BYTE_TOLERANCE,
    min_free_ram_mb: int = 0,
    min_free_vram_mb: int = 0,
) -> nn.Module:
    """Replace selected nn.Linear layers with SVDLinear matched to a byte budget or fixed rank.

    Bytes are counted with ``tnllm.compress.weight_bytes``, matching MPO accounting.
    """
    if (target_weight_bytes is None) == (rank is None):
        raise ValueError("specify exactly one of target_weight_bytes or rank")
    if isinstance(targets, str) or not targets or any(
        not isinstance(pattern, str) or not pattern for pattern in targets
    ):
        raise ValueError("targets must contain one or more module name patterns")

    min_ram = min_free_ram_mb * MIB
    min_vram = min_free_vram_mb * MIB
    require_memory(ram_bytes=min_ram, vram_bytes=min_vram)

    get_output = getattr(model, "get_output_embeddings", None)
    output_head = get_output() if callable(get_output) else None
    matched: list[tuple[str, nn.Linear]] = [
        (name, module)
        for name, module in model.named_modules()
        if name
        and type(module) is nn.Linear
        and any(fnmatchcase(name, pattern) for pattern in targets)
        and (module is not output_head or name in targets)
    ]
    if not matched:
        raise ValueError("no dense linear modules match the SVD targets")

    params_before = _parameter_count(model)
    bytes_before = weight_bytes(model)

    if target_weight_bytes is not None:
        target_dense_weight_bytes = sum(
            lin.weight.numel() * lin.weight.element_size() for _, lin in matched
        )
        untouched_bytes = bytes_before - target_dense_weight_bytes
        layer_shapes = [
            (lin.out_features, lin.in_features, lin.weight.element_size())
            for _, lin in matched
        ]
        ranks = choose_ranks_for_budget(
            layer_shapes,
            target_weight_bytes,
            untouched_bytes,
            tolerance=tolerance,
        )
    else:
        assert rank is not None
        ranks = [rank] * len(matched)

    replacements: list[tuple[str, SVDLinear]] = []
    per_layer: list[dict[str, object]] = []
    for (name, dense), layer_rank in zip(matched, ranks, strict=True):
        try:
            svd_layer = SVDLinear.from_linear(dense, layer_rank)
        except torch.OutOfMemoryError as error:
            raise InsufficientMemoryError(
                f"Memória insuficiente ao decompor {name} por SVD."
            ) from error
        replacements.append((name, svd_layer))
        per_layer.append(
            {
                "name": name,
                "before": _parameter_count(dense),
                "after": _parameter_count(svd_layer),
                "weight_bytes_before": weight_bytes(dense),
                "weight_bytes_after": weight_bytes(svd_layer),
                "bond_dim": layer_rank,
                "padding": [0, 0],
            }
        )

    for name, svd_layer in replacements:
        model.set_submodule(name, svd_layer, strict=True)

    bytes_after = weight_bytes(model)
    byte_error_ratio = (
        abs(bytes_after - target_weight_bytes) / target_weight_bytes
        if target_weight_bytes is not None
        else 0.0
    )
    if target_weight_bytes is not None and byte_error_ratio > tolerance:
        raise ValueError(
            f"measured weight_bytes={bytes_after} deviates from "
            f"target_weight_bytes={target_weight_bytes} by {byte_error_ratio:.2%} "
            f"(limit ±{tolerance:.1%})"
        )

    model.compression_report = {
        "method": "svd_flat",
        "params_total_before": params_before,
        "params_total": _parameter_count(model),
        "params_compressed_layers_before": sum(int(layer["before"]) for layer in per_layer),
        "params_compressed_layers_after": sum(int(layer["after"]) for layer in per_layer),
        "weight_bytes_before": bytes_before,
        "weight_bytes": bytes_after,
        "compression_ratio_vs_dense": bytes_before / bytes_after,
        "target_weight_bytes": target_weight_bytes,
        "byte_error_ratio": byte_error_ratio,
        "per_layer": per_layer,
    }
    return model
