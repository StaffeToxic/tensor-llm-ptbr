"""Short recovery training ("healing") for MPO cores with disjoint splits and fixed budgets."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from tnllm.evaluate.perplexity import evaluate_perplexity
from tnllm.mpo_linear import MPOLinear
from tnllm.resources import MIB, require_memory


_SPLIT_RULE_RE = re.compile(
    r"^\s*hash\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*%\s*(\d+)\s*(==|!=)\s*(\d+)\s*$"
)


class DataLeakageError(ValueError):
    """Raised when training/healing data overlaps with evaluation data."""


@dataclass(frozen=True)
class HealBudget:
    """Fixed token and wall-clock budget for MPO core recovery training."""

    tokens: int
    seq_len: int = 512
    lr: float = 1.0e-4
    max_minutes: float = 120.0
    grad_accum_steps: int = 4
    gradient_checkpointing: bool = True
    seed: int = 1234

    def __post_init__(self) -> None:
        if type(self.tokens) is not int or self.tokens < 2:
            raise ValueError(f"tokens must be an integer >= 2, got {self.tokens!r}")
        if type(self.seq_len) is not int or self.seq_len < 2:
            raise ValueError(f"seq_len must be an integer >= 2, got {self.seq_len!r}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr!r}")
        if self.max_minutes <= 0:
            raise ValueError(f"max_minutes must be > 0, got {self.max_minutes!r}")
        if type(self.grad_accum_steps) is not int or self.grad_accum_steps < 1:
            raise ValueError(
                f"grad_accum_steps must be an integer >= 1, got {self.grad_accum_steps!r}"
            )


@dataclass(frozen=True)
class HealReport:
    """Recovery training summary matching contracts/results-schema.md 'heal' block."""

    tokens: int
    seq_len: int
    minutes: float
    peak_vram_mb: float
    dataset_revision: str
    perplexity_before: float
    perplexity_after: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "seq_len": self.seq_len,
            "minutes": self.minutes,
            "peak_vram_mb": self.peak_vram_mb,
            "dataset_revision": self.dataset_revision,
            "perplexity_before": self.perplexity_before,
            "perplexity_after": self.perplexity_after,
        }


def item_hash(text: str) -> str:
    """Return a normalized SHA-256 hex digest for deduplication and overlap detection."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def assert_disjoint_splits(
    train_items: Iterable[str],
    eval_items: Iterable[str],
) -> tuple[int, int]:
    """Verify that train_items and eval_items have empty hash intersection (FR-011)."""
    eval_hashes = {item_hash(text) for text in eval_items if text and text.strip()}
    train_hashes: set[str] = set()
    overlapping: set[str] = set()
    for text in train_items:
        if not text or not text.strip():
            continue
        digest = item_hash(text)
        train_hashes.add(digest)
        if digest in eval_hashes:
            overlapping.add(digest)

    if overlapping:
        raise DataLeakageError(
            f"Sobreposição detectada entre treino (healing) e avaliação: "
            f"{len(overlapping)} item(ns) repetido(s) por hash."
        )
    return len(train_hashes), len(eval_hashes)


def is_eval_row(row: Mapping[str, Any], split_rule: str) -> bool:
    """Evaluate a deterministic hash split_rule (e.g. 'hash(title) % 10 == 0')."""
    match = _SPLIT_RULE_RE.match(split_rule)
    if not match:
        raise ValueError(f"unsupported split_rule: {split_rule!r}")
    field_name, mod_str, op, rem_str = match.groups()
    mod = int(mod_str)
    rem = int(rem_str)
    raw_val = str(row.get(field_name, ""))
    digest = hashlib.sha256(raw_val.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % mod
    return (bucket == rem) if op == "==" else (bucket != rem)


def is_heal_row(row: Mapping[str, Any], eval_split_rule: str) -> bool:
    """Return the exact complement of is_eval_row for disjoint healing data."""
    return not is_eval_row(row, eval_split_rule)


def freeze_non_mpo_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Freeze all parameters except MPOLinear cores (and MPO biases) and return them."""
    for param in model.parameters():
        param.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, MPOLinear):
            for core in module.cores:
                core.requires_grad_(True)
                trainable.append(core)
            if module.bias is not None:
                module.bias.requires_grad_(True)
                trainable.append(module.bias)

    if not trainable:
        raise ValueError("model contains no MPOLinear layers to heal")
    return trainable


def _infer_device(model: nn.Module, device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _chunk_token_ids(token_ids: list[int], seq_len: int) -> list[list[int]]:
    chunks: list[list[int]] = []
    for start in range(0, len(token_ids), seq_len):
        chunk = token_ids[start : start + seq_len]
        if len(chunk) >= 2:
            chunks.append(chunk)
    return chunks


def heal_model(
    model: nn.Module,
    tokenizer: Any,
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    *,
    budget: HealBudget,
    dataset_revision: str,
    eval_context: int = 1024,
    eval_stride: int = 512,
    eval_max_tokens: int | None = None,
    device: torch.device | str | None = None,
    min_free_ram_mb: int = 0,
    min_free_vram_mb: int = 0,
) -> HealReport:
    """Train MPOLinear cores on disjoint training texts under fixed token and time budgets.

    Uses batch size 1, gradient accumulation, optional gradient checkpointing,
    and strict hash-based disjointness verification against ``eval_texts``.
    """
    if not isinstance(dataset_revision, str) or not dataset_revision.strip():
        raise ValueError("dataset_revision must be a non-empty string")

    dev = _infer_device(model, device)
    require_memory(
        ram_bytes=min_free_ram_mb * MIB,
        vram_bytes=(min_free_vram_mb * MIB) if dev.type == "cuda" else 0,
        device=dev if dev.type == "cuda" else None,
    )

    eval_list = [t for t in eval_texts if t and t.strip()]
    if not eval_list:
        raise ValueError("eval_texts must contain at least one non-empty text")
    eval_hashes = {item_hash(t) for t in eval_list}

    # Stream and hash-check every training text against eval_hashes before tokenizing
    train_token_ids: list[int] = []
    for text in train_texts:
        if not text or not text.strip():
            continue
        if item_hash(text) in eval_hashes:
            raise DataLeakageError(
                "Sobreposição detectada entre treino (healing) e avaliação: "
                "um item de treino tem o mesmo hash de um item de avaliação."
            )
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if encoded:
            train_token_ids.extend(encoded)
        if len(train_token_ids) >= budget.tokens:
            break

    chunks = _chunk_token_ids(train_token_ids, budget.seq_len)
    if not chunks:
        raise ValueError("train_texts did not produce any sequence chunks of length >= 2")

    torch.manual_seed(budget.seed)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(budget.seed)

    # Measure perplexity before healing
    ppl_before = evaluate_perplexity(
        model,
        tokenizer,
        eval_list,
        context=eval_context,
        stride=eval_stride,
        max_tokens=eval_max_tokens,
        device=dev,
    ).value

    trainable = freeze_non_mpo_parameters(model)

    prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    gc_enabled = False
    if budget.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        gc_enabled = True

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    optimizer = torch.optim.AdamW(trainable, lr=budget.lr)
    model.train()

    t0 = time.perf_counter()
    tokens_seen = 0
    accum_counter = 0
    chunk_idx = 0
    optimizer.zero_grad(set_to_none=True)

    try:
        while tokens_seen < budget.tokens:
            elapsed_min = (time.perf_counter() - t0) / 60.0
            if elapsed_min >= budget.max_minutes:
                break

            chunk = chunks[chunk_idx % len(chunks)]
            chunk_idx += 1

            # Batch size 1 (D6)
            input_ids = torch.tensor([chunk], dtype=torch.long, device=dev)
            outputs = model(input_ids=input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs

            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )
            (loss / budget.grad_accum_steps).backward()

            tokens_seen += len(chunk)
            accum_counter += 1

            if accum_counter >= budget.grad_accum_steps:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0

        if accum_counter > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    finally:
        if gc_enabled and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if prev_use_cache is not None and hasattr(model, "config"):
            model.config.use_cache = prev_use_cache
        model.eval()

    minutes = round((time.perf_counter() - t0) / 60.0, 4)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(dev) / MIB, 2)
        if (dev.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    ppl_after = evaluate_perplexity(
        model,
        tokenizer,
        eval_list,
        context=eval_context,
        stride=eval_stride,
        max_tokens=eval_max_tokens,
        device=dev,
    ).value

    return HealReport(
        tokens=tokens_seen,
        seq_len=budget.seq_len,
        minutes=minutes,
        peak_vram_mb=peak_vram_mb,
        dataset_revision=dataset_revision,
        perplexity_before=float(ppl_before),
        perplexity_after=float(ppl_after),
    )
