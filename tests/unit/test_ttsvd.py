from math import prod

import pytest
import tensorly as tl
import torch
from tensorly.decomposition import tensor_train_matrix

from tnllm.factorize import factorize
from tnllm.ttsvd import decompose, reconstruct


@pytest.mark.parametrize(
    ("size", "count", "expected"),
    [
        (2048, 3, (8, 16, 16)),
        (24, 3, (2, 3, 4)),
        (7, 3, (2, 2, 2)),
        (11, 3, (2, 2, 3)),
        (17, 2, (3, 6)),
        (17, 1, (17,)),
        (1, 3, (1, 1, 1)),
    ],
)
def test_balanced_factorization(size, count, expected):
    assert factorize(size, count) == expected


@pytest.mark.parametrize("shape", [(12, 18), (7, 11), (1, 1)])
def test_full_rank_reconstruction_in_float32(shape):
    weight = torch.randn(*shape, generator=torch.Generator().manual_seed(1234))
    cores = decompose(weight)

    padded = reconstruct(cores)
    out_features, in_features = shape
    assert padded.shape == tuple(prod(factorize(size)) for size in shape)
    for padding in (padded[out_features:, :], padded[:, in_features:]):
        torch.testing.assert_close(padding, torch.zeros_like(padding), atol=1e-5, rtol=0)

    restored = reconstruct(cores, shape)
    error = torch.linalg.matrix_norm(restored - weight) / torch.linalg.matrix_norm(weight)
    assert error.item() <= 1e-5


def test_truncated_cores_match_parameter_formula_and_tensorly():
    out_factors, in_factors = (2, 2, 3), (2, 3, 3)
    ranks = (1, 2, 2, 1)
    weight = torch.randn(
        12, 18, generator=torch.Generator().manual_seed(1234), dtype=torch.float64
    )
    cores = decompose(weight, bond_dim=2)

    expected_shapes = list(zip(ranks[:-1], out_factors, in_factors, ranks[1:], strict=True))
    assert [tuple(core.shape) for core in cores] == expected_shapes
    assert sum(core.numel() for core in cores) == sum(map(prod, expected_shapes)) == 50
    assert all(
        core.untyped_storage().nbytes() == core.numel() * core.element_size()
        for core in cores
    )

    reference = tensor_train_matrix(weight.numpy().reshape(out_factors + in_factors), rank=ranks)
    expected = torch.from_numpy(tl.tt_matrix_to_matrix(reference))
    torch.testing.assert_close(reconstruct(cores), expected)


def test_single_core_keeps_weights_without_aliasing():
    weight = torch.arange(15, dtype=torch.float32).reshape(3, 5).T
    cores = decompose(weight.requires_grad_(), bond_dim=1, factors=1)

    assert cores[0].shape == (1, 5, 3, 1)
    assert not cores[0].requires_grad
    assert cores[0].data_ptr() != weight.data_ptr()
    torch.testing.assert_close(reconstruct(cores), weight, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_weights_keep_dtype(dtype):
    weight = torch.eye(8, dtype=dtype)
    cores = decompose(weight)

    assert all(core.dtype == dtype and core.device == weight.device for core in cores)
    torch.testing.assert_close(reconstruct(cores), weight, atol=1e-2, rtol=0)
