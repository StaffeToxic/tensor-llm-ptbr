"""Linear projection implemented by contracting activations with MPO cores."""

from collections.abc import Sequence
from math import prod

import torch
from torch import Tensor, nn
from torch.nn.functional import pad

from tnllm.ttsvd import decompose


class MPOLinear(nn.Module):
    """A linear layer with trainable MPO cores in (left, out, in, right) order.

    Set in_features and out_features to the original sizes for padded cores.
    Otherwise, each feature size is inferred from the corresponding factors.
    """

    def __init__(
        self,
        cores: Sequence[Tensor],
        *,
        in_features: int | None = None,
        out_features: int | None = None,
        bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        if not cores:
            raise ValueError("at least one MPO core is required")

        left_bond = 1
        for core in cores:
            if core.ndim != 4 or core.numel() == 0 or core.shape[0] != left_bond:
                raise ValueError("MPO cores must be nonempty 4D tensors with matching bonds")
            if core.dtype != cores[0].dtype or core.device != cores[0].device:
                raise ValueError("MPO cores must share a dtype and device")
            left_bond = core.shape[-1]
        if left_bond != 1:
            raise ValueError("the last MPO bond must have size one")

        self.in_factors = tuple(core.shape[2] for core in cores)
        self.out_factors = tuple(core.shape[1] for core in cores)
        self.padded_in_features = prod(self.in_factors)
        padded_out_features = prod(self.out_factors)
        self.in_features = self.padded_in_features if in_features is None else in_features
        self.out_features = padded_out_features if out_features is None else out_features
        if not 0 < self.in_features <= self.padded_in_features:
            raise ValueError("in_features must fit within the padded input size")
        if not 0 < self.out_features <= padded_out_features:
            raise ValueError("out_features must fit within the padded output size")

        self.cores = nn.ParameterList(
            nn.Parameter(core.detach().clone(memory_format=torch.contiguous_format))
            for core in cores
        )
        if bias is None:
            self.register_parameter("bias", None)
        else:
            if bias.shape != (self.out_features,):
                raise ValueError("bias must have shape (out_features,)")
            if bias.device != cores[0].device or bias.dtype != cores[0].dtype:
                raise ValueError("bias must share the dtype and device of the cores")
            self.bias = nn.Parameter(bias.detach().clone())

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, bond_dim: int | None = None, *, factors: int = 3
    ) -> "MPOLinear":
        """Initialize cores by TT-SVD and copy the dense layer's bias."""
        layer = cls(
            decompose(linear.weight, bond_dim, factors=factors),
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias,
        )
        layer.cores.requires_grad_(linear.weight.requires_grad)
        if layer.bias is not None:
            layer.bias.requires_grad_(linear.bias.requires_grad)
        return layer.train(linear.training)

    def forward(self, input: Tensor) -> Tensor:
        if input.ndim == 0 or input.shape[-1] != self.in_features:
            raise ValueError(f"expected input with {self.in_features} features")

        batch_shape = input.shape[:-1]
        batch_size = prod(batch_shape)
        padding = self.padded_in_features - self.in_features
        state = pad(input, (0, padding)) if padding else input
        remaining_inputs = self.padded_in_features
        produced_outputs = 1

        # Each step consumes one input factor from the right and prepends
        # its output factor to the suffix already produced.
        for core in reversed(self.cores):
            _, out_factor, in_factor, right_bond = core.shape
            remaining_inputs //= in_factor
            state = state.reshape(
                batch_size, remaining_inputs, in_factor, right_bond, produced_outputs
            )
            state = torch.einsum("bairz,loir->baloz", state, core)
            produced_outputs *= out_factor

        output = state.reshape(*batch_shape, produced_outputs)[..., : self.out_features]
        if self.bias is not None:
            output = output + self.bias.to(dtype=output.dtype)
        return output
