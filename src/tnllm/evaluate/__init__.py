"""Evaluation primitives for perplexity and inference speed."""

from tnllm.evaluate.perplexity import (
    PerplexityResult,
    compute_perplexity_from_ids,
    evaluate_perplexity,
)
from tnllm.evaluate.speed import SpeedMetric, SpeedResult, measure_speed

__all__ = [
    "PerplexityResult",
    "SpeedMetric",
    "SpeedResult",
    "compute_perplexity_from_ids",
    "evaluate_perplexity",
    "measure_speed",
]
