"""Wrapper for eduagarcia/lm-evaluation-harness-pt with pinned commit and invalid-response counting."""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


PINNED_HARNESS_COMMIT = "ab24923bb1fd9d840c59ce482c144f176f078a7a"
DEFAULT_PILOT_LIMIT = 20
INVALID_FALLBACK = "[invalid]"


class HarnessError(RuntimeError):
    """Raised when the evaluation harness is missing, misconfigured, or at the wrong commit."""


@dataclass(frozen=True)
class TaskHarnessResult:
    task: str
    f1_macro: float | None
    accuracy: float | None
    n: int
    invalid: int
    extra_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "f1_macro": self.f1_macro,
            "accuracy": self.accuracy,
            "n": self.n,
            "invalid": self.invalid,
        }
        for key, value in self.extra_metrics.items():
            if key not in payload:
                payload[key] = value
        return payload


def get_installed_harness_commit(package_name: str = "lm-eval") -> str | None:
    """Return the installed git commit SHA for lm-eval from PEP 610 direct_url.json."""
    try:
        dist = importlib.metadata.distribution(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None

    direct_url_text = dist.read_text("direct_url.json")
    if not direct_url_text:
        return None

    try:
        data = json.loads(direct_url_text)
    except json.JSONDecodeError:
        return None

    vcs_info = data.get("vcs_info")
    if not isinstance(vcs_info, Mapping):
        return None
    commit_id = vcs_info.get("commit_id")
    if not isinstance(commit_id, str) or not commit_id.strip():
        return None
    return commit_id.strip()


def verify_harness_commit(
    expected_commit: str = PINNED_HARNESS_COMMIT,
    *,
    installed_commit: str | None = None,
) -> str:
    """Verify that the installed lm-evaluation-harness-pt matches expected_commit."""
    if not isinstance(expected_commit, str) or not expected_commit.strip():
        raise HarnessError("expected_commit must be a non-empty git commit SHA")

    actual = (
        installed_commit
        if installed_commit is not None
        else get_installed_harness_commit()
    )
    if actual is None:
        raise HarnessError(
            "lm-eval is not installed from a pinned git commit; "
            "run 'uv sync --locked --group harness'"
        )
    if actual.lower() != expected_commit.strip().lower():
        raise HarnessError(
            f"lm-eval commit mismatch: expected {expected_commit!r}, found {actual!r}"
        )
    return actual


def is_invalid_response(filtered_resp: Any, fallback: str = INVALID_FALLBACK) -> bool:
    """Return True when a sample's filtered response represents an invalid model answer."""
    if filtered_resp is None:
        return True
    if isinstance(filtered_resp, str):
        stripped = filtered_resp.strip()
        return stripped == "" or stripped == fallback
    if isinstance(filtered_resp, (list, tuple)):
        if len(filtered_resp) == 0:
            return True
        return all(is_invalid_response(item, fallback=fallback) for item in filtered_resp)
    return False


def count_invalid_responses(
    task_samples: Sequence[Mapping[str, Any]],
    *,
    fallback: str = INVALID_FALLBACK,
) -> int:
    """Count samples whose filtered response fell back to invalid/empty."""
    invalid = 0
    for sample in task_samples:
        if is_invalid_response(sample.get("filtered_resps"), fallback=fallback):
            invalid += 1
    return invalid


def _extract_metric(task_results: Mapping[str, Any], base_name: str) -> float | None:
    """Find a metric value ignoring filter suffixes (e.g. 'f1_macro,all' -> 'f1_macro')."""
    if base_name in task_results:
        val = task_results[base_name]
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    prefix = f"{base_name},"
    for key, val in task_results.items():
        if key.startswith(prefix) and "_stderr" not in key:
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
    return None


def extract_harness_results(
    raw_output: Mapping[str, Any],
    tasks: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Normalize lm_eval.simple_evaluate output to contracts/results-schema.md format."""
    if not isinstance(raw_output, Mapping):
        raise HarnessError(
            f"expected mapping from lm_eval.simple_evaluate, got {type(raw_output).__name__}"
        )

    results_block = raw_output.get("results")
    if not isinstance(results_block, Mapping):
        raise HarnessError("lm_eval output is missing 'results' mapping")

    samples_block = raw_output.get("samples")
    if not isinstance(samples_block, Mapping):
        samples_block = {}

    n_samples_block = raw_output.get("n-samples")
    if not isinstance(n_samples_block, Mapping):
        n_samples_block = {}

    normalized: dict[str, dict[str, Any]] = {}
    for task_name in tasks:
        if task_name not in results_block:
            raise HarnessError(f"task {task_name!r} not found in lm_eval results")
        task_metrics = results_block[task_name]
        if not isinstance(task_metrics, Mapping):
            raise HarnessError(f"invalid metrics mapping for task {task_name!r}")

        task_samples = samples_block.get(task_name)
        if isinstance(task_samples, Sequence) and not isinstance(task_samples, (str, bytes)):
            n = len(task_samples)
            invalid = count_invalid_responses(task_samples)
        else:
            raw_n = task_metrics.get("samples")
            if raw_n is None and isinstance(n_samples_block.get(task_name), Mapping):
                raw_n = n_samples_block[task_name].get("effective")
            if raw_n is None or isinstance(raw_n, bool) or not isinstance(raw_n, int):
                raise HarnessError(
                    f"could not determine sample count for task {task_name!r}; "
                    "ensure log_samples=True"
                )
            n = raw_n
            invalid = 0

        f1_macro = _extract_metric(task_metrics, "f1_macro")
        accuracy = _extract_metric(task_metrics, "acc")
        if accuracy is None:
            accuracy = _extract_metric(task_metrics, "accuracy")

        extra: dict[str, float] = {}
        for key, val in task_metrics.items():
            if key in {"alias", "samples"} or "_stderr" in key:
                continue
            base = key.split(",", 1)[0]
            if base in {"f1_macro", "acc", "accuracy"}:
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                extra[base] = float(val)

        task_res = TaskHarnessResult(
            task=task_name,
            f1_macro=f1_macro,
            accuracy=accuracy,
            n=n,
            invalid=invalid,
            extra_metrics=extra,
        )
        normalized[task_name] = task_res.to_dict()

    return normalized


def resolve_limit(*, limit: int | None, pilot: bool, pilot_limit: int = DEFAULT_PILOT_LIMIT) -> int | None:
    """Resolve effective sample limit for full vs. pilot mode."""
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1 when provided, got {limit}")
    if pilot_limit < 1:
        raise ValueError(f"pilot_limit must be >= 1, got {pilot_limit}")
    if not pilot:
        return limit
    if limit is None:
        return pilot_limit
    return min(limit, pilot_limit)


def run_harness(
    model: Any,
    tokenizer: Any | None = None,
    *,
    tasks: Sequence[str] = ("faquad_nli",),
    limit: int | None = None,
    pilot: bool = False,
    pilot_limit: int = DEFAULT_PILOT_LIMIT,
    expected_commit: str = PINNED_HARNESS_COMMIT,
    batch_size: int | str = 1,
    num_fewshot: int | None = None,
    apply_chat_template: bool = False,
    bootstrap_iters: int = 0,
    device: str | None = None,
    simple_evaluate_fn: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Run lm-evaluation-harness-pt tasks and return results-schema compatible metrics.

    Parameters
    ----------
    model:
        An ``lm_eval.api.model.LM`` instance, a ``transformers.PreTrainedModel``
        (requires ``tokenizer``), or a model registry name string (e.g. ``"hf"``).
    tokenizer:
        Hugging Face tokenizer when ``model`` is an already-loaded ``PreTrainedModel``.
    tasks:
        Sequence of harness task names (default: ``("faquad_nli",)``).
    limit:
        Optional per-task example cap; ``None`` runs the full split unless ``pilot=True``.
    pilot:
        When ``True``, caps evaluation to ``pilot_limit`` examples per task.
    expected_commit:
        Pinned git SHA of ``eduagarcia/lm-evaluation-harness-pt`` to verify before running.
    simple_evaluate_fn:
        Optional injectable replacement for ``lm_eval.simple_evaluate`` (useful in tests).
    """
    if not tasks:
        raise ValueError("tasks must be a non-empty sequence of task names")

    verify_harness_commit(expected_commit)
    effective_limit = resolve_limit(limit=limit, pilot=pilot, pilot_limit=pilot_limit)

    if simple_evaluate_fn is not None:
        raw_output = simple_evaluate_fn(
            model=model,
            tasks=list(tasks),
            limit=effective_limit,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            bootstrap_iters=bootstrap_iters,
            log_samples=True,
        )
        return extract_harness_results(raw_output, tasks)

    try:
        import lm_eval
        from lm_eval.api.model import LM
        from lm_eval.models.huggingface import HFLM
    except ImportError as exc:
        raise HarnessError(
            "lm-eval is not installed; run 'uv sync --locked --group harness'"
        ) from exc

    if isinstance(model, LM) or isinstance(model, str):
        lm_obj: Any = model
    else:
        if tokenizer is None:
            raise ValueError(
                "tokenizer must be provided when passing a pre-loaded model to run_harness"
            )
        model_max_len = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        lm_obj = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_batch_size=int(batch_size) if isinstance(batch_size, int) else 4,
            max_length=int(model_max_len) if isinstance(model_max_len, int) else None,
            device=device or str(getattr(model, "device", "cpu")),
            apply_chat_template=apply_chat_template,
        )
        # lm-eval 0.4.1 omits self.gpus when pretrained is an in-memory PreTrainedModel.
        if not hasattr(lm_obj, "gpus"):
            lm_obj.gpus = 1 if str(getattr(lm_obj, "_device", "cpu")).startswith("cuda") else 0

    raw_output = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=list(tasks),
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        device=device,
        limit=effective_limit,
        bootstrap_iters=bootstrap_iters,
        log_samples=True,
    )
    if raw_output is None:
        raise HarnessError("lm_eval.simple_evaluate returned None (non-zero rank?)")

    return extract_harness_results(raw_output, tasks)
