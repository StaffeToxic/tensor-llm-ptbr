"""Inference speed benchmarking (TTFT, prefill, decode) with CUDA events and CPU fallback."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class SpeedMetric:
    median: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return {"median": self.median, "std": self.std}


@dataclass(frozen=True)
class SpeedResult:
    ttft_ms: SpeedMetric
    prefill_tok_s: SpeedMetric
    decode_tok_s: SpeedMetric
    device: str

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {
            "ttft_ms": self.ttft_ms.to_dict(),
            "prefill_tok_s": self.prefill_tok_s.to_dict(),
            "decode_tok_s": self.decode_tok_s.to_dict(),
        }


def _infer_device(model: torch.nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _infer_vocab_size(model: torch.nn.Module, vocab_size: int | None) -> int:
    if vocab_size is not None:
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        return vocab_size
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "vocab_size", None) is not None:
        return int(cfg.vocab_size)
    raise ValueError("vocab_size could not be inferred from model.config; pass vocab_size explicitly")


def _summarize(samples: list[float]) -> SpeedMetric:
    med = float(statistics.median(samples))
    std = float(statistics.stdev(samples)) if len(samples) >= 2 else 0.0
    return SpeedMetric(median=med, std=std)


def _forward_step(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    past_key_values: Any = None,
) -> tuple[torch.Tensor, Any]:
    if past_key_values is not None:
        out = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
    else:
        try:
            out = model(input_ids=input_ids, use_cache=True)
        except TypeError:
            out = model(input_ids=input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    next_cache = getattr(out, "past_key_values", None)
    return logits, next_cache


def _run_once_cuda(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    new_tokens: int,
    device: torch.device,
) -> tuple[float, float]:
    """Run one prefill + decode pass timed with torch.cuda.Event."""
    prefill_start = torch.cuda.Event(enable_timing=True)
    prefill_end = torch.cuda.Event(enable_timing=True)
    decode_start = torch.cuda.Event(enable_timing=True)
    decode_end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize(device)
    prefill_start.record()
    logits, past_kv = _forward_step(model, input_ids)
    next_token = logits[:, -1:, :].argmax(dim=-1)
    prefill_end.record()

    decode_start.record()
    seq = input_ids
    for _ in range(new_tokens - 1):
        if past_kv is not None:
            logits, past_kv = _forward_step(model, next_token, past_key_values=past_kv)
        else:
            seq = torch.cat([seq, next_token], dim=1)
            logits, past_kv = _forward_step(model, seq)
        next_token = logits[:, -1:, :].argmax(dim=-1)
    decode_end.record()

    torch.cuda.synchronize(device)
    ttft_ms = float(prefill_start.elapsed_time(prefill_end))
    decode_ms = float(decode_start.elapsed_time(decode_end))
    return ttft_ms, decode_ms


def _run_once_cpu(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    new_tokens: int,
) -> tuple[float, float]:
    """Run one prefill + decode pass timed with time.perf_counter (CPU fallback)."""
    t0 = time.perf_counter()
    logits, past_kv = _forward_step(model, input_ids)
    next_token = logits[:, -1:, :].argmax(dim=-1)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    seq = input_ids
    for _ in range(new_tokens - 1):
        if past_kv is not None:
            logits, past_kv = _forward_step(model, next_token, past_key_values=past_kv)
        else:
            seq = torch.cat([seq, next_token], dim=1)
            logits, past_kv = _forward_step(model, seq)
        next_token = logits[:, -1:, :].argmax(dim=-1)
    t3 = time.perf_counter()

    ttft_ms = (t1 - t0) * 1000.0
    decode_ms = (t3 - t2) * 1000.0
    return ttft_ms, decode_ms


def measure_speed(
    model: torch.nn.Module,
    *,
    context: int = 512,
    new_tokens: int = 128,
    warmup: int = 3,
    repeats: int = 10,
    vocab_size: int | None = None,
    device: torch.device | str | None = None,
    seed: int = 1234,
) -> SpeedResult:
    """Measure TTFT, prefill throughput, and decode throughput.

    Uses ``torch.cuda.Event(enable_timing=True)`` on CUDA devices and falls back
    to ``time.perf_counter()`` on CPU.
    """
    if context < 1:
        raise ValueError(f"context must be >= 1, got {context}")
    if new_tokens < 1:
        raise ValueError(f"new_tokens must be >= 1, got {new_tokens}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    dev = _infer_device(model, device)
    use_cuda = dev.type == "cuda" and torch.cuda.is_available()
    vocab = _infer_vocab_size(model, vocab_size)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(0, vocab, (1, context), generator=gen, dtype=torch.long).to(dev)

    was_training = model.training
    model.eval()

    ttft_samples: list[float] = []
    prefill_samples: list[float] = []
    decode_samples: list[float] = []

    try:
        with torch.inference_mode():
            for _ in range(warmup):
                if use_cuda:
                    _run_once_cuda(model, input_ids, new_tokens, dev)
                else:
                    _run_once_cpu(model, input_ids, new_tokens)

            for _ in range(repeats):
                if use_cuda:
                    ttft_ms, decode_ms = _run_once_cuda(model, input_ids, new_tokens, dev)
                else:
                    ttft_ms, decode_ms = _run_once_cpu(model, input_ids, new_tokens)

                ttft_s = max(ttft_ms / 1000.0, 1e-9)
                prefill_tok_s = context / ttft_s

                if new_tokens > 1:
                    decode_s = max(decode_ms / 1000.0, 1e-9)
                    decode_tok_s = (new_tokens - 1) / decode_s
                else:
                    decode_tok_s = 1.0 / ttft_s

                ttft_samples.append(ttft_ms)
                prefill_samples.append(prefill_tok_s)
                decode_samples.append(decode_tok_s)
    finally:
        if was_training:
            model.train()

    return SpeedResult(
        ttft_ms=_summarize(ttft_samples),
        prefill_tok_s=_summarize(prefill_samples),
        decode_tok_s=_summarize(decode_samples),
        device=str(dev),
    )
