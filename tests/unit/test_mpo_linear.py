import pytest
import torch
from torch import Tensor, nn
from torch.nn.functional import linear
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from tnllm.mpo_linear import MPOLinear
from tnllm.ttsvd import reconstruct


@pytest.fixture
def dense_and_inputs():
    generator = torch.Generator().manual_seed(1234)
    dense = nn.Linear(11, 7, dtype=torch.float32)
    with torch.no_grad():
        dense.weight.copy_(torch.randn(7, 11, generator=generator) * 0.2)
        dense.bias.copy_(torch.randn(7, generator=generator) * 0.2)
    inputs = torch.randn(3, 2, 11, generator=generator).transpose(0, 1)
    return dense, inputs


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_full_rank_matches_linear(dense_and_inputs, dtype):
    dense, inputs = dense_and_inputs
    dense = dense.to(dtype=dtype)
    inputs = inputs.to(dtype)
    mpo = MPOLinear.from_linear(dense)

    actual = mpo(inputs)
    expected = dense(inputs)
    assert actual.dtype == expected.dtype == dtype
    assert actual.shape == expected.shape == (2, 3, 7)
    if dtype == torch.bfloat16:
        relative_error = torch.linalg.vector_norm(actual.float() - expected.float())
        relative_error /= torch.linalg.vector_norm(expected.float())
        assert relative_error.item() <= 1e-2
    else:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_corrupt_core_breaks_equivalence(dense_and_inputs):
    dense, inputs = dense_and_inputs
    mpo = MPOLinear.from_linear(dense)
    expected = dense(inputs)
    torch.testing.assert_close(mpo(inputs), expected, atol=1e-4, rtol=0)

    with torch.no_grad():
        mpo.cores[1].mul_(1.01)

    with pytest.raises(AssertionError, match="Tensor-likes are not close"):
        torch.testing.assert_close(mpo(inputs), expected, atol=1e-4, rtol=0)


class RejectDenseWeight(TorchDispatchMode):
    def __init__(self, dense_elements):
        self.dense_elements = dense_elements

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(output):
            # The low-rank, batch-one fixture keeps every valid activation
            # smaller than a dense weight, including reshaped temporaries.
            if isinstance(tensor, Tensor) and tensor.numel() >= self.dense_elements:
                raise AssertionError(f"{func} produced a tensor as large as the dense weight")
        return output


def test_forward_does_not_materialize_dense_weight():
    dense = nn.Linear(64, 64, bias=False, dtype=torch.float32)
    mpo = MPOLinear.from_linear(dense, bond_dim=2)
    inputs = torch.ones(1, 64)
    expected = linear(inputs, reconstruct(mpo.cores))

    with RejectDenseWeight(dense.weight.numel()):
        actual = mpo(inputs)

    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)


def test_gradients_reach_all_cores_and_bias(dense_and_inputs):
    dense, inputs = dense_and_inputs
    inputs.requires_grad_()
    mpo = MPOLinear.from_linear(dense, bond_dim=2)

    mpo(inputs).square().sum().backward()

    for parameter in (*mpo.cores, mpo.bias, inputs):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert dense.weight.grad is None
    assert dense.bias.grad is None


@pytest.mark.parametrize("shape", [(11,), (0, 11)])
def test_bias_free_single_core_accepts_vector_and_empty_batch(shape):
    dense = nn.Linear(11, 7, bias=False, dtype=torch.float32)
    inputs = torch.ones(shape)
    mpo = MPOLinear.from_linear(dense, factors=1)

    assert mpo.bias is None
    torch.testing.assert_close(mpo(inputs), dense(inputs), atol=1e-4, rtol=0)
