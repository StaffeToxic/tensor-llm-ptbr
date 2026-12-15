"""Compression baselines (bitsandbytes int8/NF4 and budget-matched flat SVD)."""

from tnllm.baselines.quant_bnb import (
    bnb_config,
    quantize_int8,
    quantize_model,
    quantize_nf4,
)
from tnllm.baselines.svd_flat import (
    SVDLinear,
    choose_ranks_for_budget,
    compress_svd_flat,
)

__all__ = [
    "SVDLinear",
    "bnb_config",
    "choose_ranks_for_budget",
    "compress_svd_flat",
    "quantize_int8",
    "quantize_model",
    "quantize_nf4",
]
