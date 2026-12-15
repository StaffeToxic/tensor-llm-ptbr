"""Sliding-window perplexity evaluation where each token is scored once."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PerplexityResult:
    value: float
    tokens: int
    nll_per_byte: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "tokens": self.tokens,
            "nll_per_byte": self.nll_per_byte,
        }


def _infer_device(model: torch.nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def compute_perplexity_from_ids(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    context: int,
    stride: int,
    total_bytes: int | None = None,
    device: torch.device | str | None = None,
) -> PerplexityResult:
    """Compute sliding-window perplexity over a token sequence, scoring each token once.

    Parameters
    ----------
    model:
        Causal language model returning an object with ``.logits`` (or a raw logits
        tensor) of shape ``(batch, seq_len, vocab_size)``.
    input_ids:
        1D ``(L,)`` or 2D ``(1, L)`` integer tensor of token IDs with ``L >= 2``.
    context:
        Maximum window length (>= 2).
    stride:
        Step size between consecutive windows (``1 <= stride <= context``).
    total_bytes:
        Optional UTF-8 byte length corresponding to the evaluated text for
        computing ``nll_per_byte``.
    device:
        Target device; inferred from ``model`` parameters when omitted.
    """
    if context < 2:
        raise ValueError(f"context must be >= 2, got {context}")
    if stride < 1 or stride > context:
        raise ValueError(f"stride must satisfy 1 <= stride <= context ({context}), got {stride}")
    if total_bytes is not None and total_bytes <= 0:
        raise ValueError(f"total_bytes must be > 0 when provided, got {total_bytes}")

    if input_ids.ndim == 1:
        ids = input_ids.unsqueeze(0)
    elif input_ids.ndim == 2 and input_ids.size(0) == 1:
        ids = input_ids
    else:
        raise ValueError(
            f"input_ids must have shape (L,) or (1, L), got {tuple(input_ids.shape)}"
        )

    seq_len = int(ids.size(1))
    if seq_len < 2:
        raise ValueError(f"input_ids must contain at least 2 tokens, got {seq_len}")

    dev = _infer_device(model, device)
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    prev_end_loc = 0

    try:
        with torch.inference_mode():
            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + context, seq_len)
                trg_len = end_loc - prev_end_loc
                if trg_len <= 0:
                    break

                window = ids[:, begin_loc:end_loc].to(dev)
                targets = window.clone()
                if trg_len < window.size(1):
                    targets[:, :-trg_len] = -100

                outputs = model(input_ids=window)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs

                shift_logits = logits[:, :-1, :].float()
                shift_labels = targets[:, 1:]

                n_scored = int((shift_labels != -100).sum().item())
                if n_scored > 0:
                    loss_sum = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    total_nll += float(loss_sum.item())
                    total_tokens += n_scored

                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break
    finally:
        if was_training:
            model.train()

    if total_tokens == 0:
        raise ValueError("no tokens were scored during perplexity evaluation")

    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll)
    nll_per_byte = (total_nll / total_bytes) if total_bytes is not None else None
    return PerplexityResult(value=ppl, tokens=total_tokens, nll_per_byte=nll_per_byte)


def evaluate_perplexity(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Iterable[str],
    *,
    context: int = 1024,
    stride: int = 512,
    max_tokens: int | None = None,
    device: torch.device | str | None = None,
) -> PerplexityResult:
    """Tokenize texts (optionally capped at max_tokens) and compute sliding-window PPL."""
    if max_tokens is not None and max_tokens < 2:
        raise ValueError(f"max_tokens must be >= 2 when provided, got {max_tokens}")

    token_ids: list[int] = []
    for text in texts:
        if not text:
            continue
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if not encoded:
            continue
        token_ids.extend(encoded)
        if max_tokens is not None and len(token_ids) >= max_tokens:
            token_ids = token_ids[:max_tokens]
            break

    if len(token_ids) < 2:
        raise ValueError(
            f"corpus produced fewer than 2 tokens ({len(token_ids)}); cannot compute perplexity"
        )

    decoded = tokenizer.decode(token_ids, skip_special_tokens=False)
    total_bytes = max(len(decoded.encode("utf-8")), 1)
    ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    return compute_perplexity_from_ids(
        model,
        ids_tensor,
        context=context,
        stride=stride,
        total_bytes=total_bytes,
        device=device,
    )
