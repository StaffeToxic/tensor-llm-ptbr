"""Result JSON schema validation, environment capture, git_dirty check, and I/O."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping

import torch
import transformers


SUPPORTED_RESULT_SCHEMA_VERSION = 1

README_RESULTS_START = "<!-- results:start -->"
README_RESULTS_END = "<!-- results:end -->"
_README_RESULTS_RE = re.compile(
    re.escape(README_RESULTS_START) + r".*?" + re.escape(README_RESULTS_END),
    re.DOTALL,
)

PIPELINE_OUTPUT_PREFIXES = ("results/", "docs/figures/")
PIPELINE_OUTPUT_FILES = frozenset({"docs/resultados.md"})

TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "experiment",
        "variant",
        "model",
        "size",
        "quality",
        "speed",
        "memory",
        "heal",
        "environment",
        "seed",
        "started_at",
        "duration_s",
        "missing",
    }
)

VARIANT_KEYS = frozenset({"kind", "label", "params"})
MODEL_KEYS = frozenset({"id", "revision", "license", "dtype"})
SIZE_KEYS = frozenset(
    {
        "params_total",
        "params_compressed_layers_before",
        "params_compressed_layers_after",
        "weight_bytes",
        "compression_ratio_vs_dense",
        "per_layer",
    }
)
PER_LAYER_KEYS = frozenset({"name", "before", "after", "bond_dim", "padding"})
QUALITY_KEYS = frozenset({"perplexity", "harness"})
PERPLEXITY_KEYS = frozenset({"value", "tokens", "nll_per_byte"})
SPEED_KEYS = frozenset({"ttft_ms", "prefill_tok_s", "decode_tok_s"})
SPEED_STAT_KEYS = frozenset({"median", "std"})
MEMORY_KEYS = frozenset({"peak_vram_mb", "peak_ram_mb", "compress_peak_vram_mb"})
HEAL_KEYS = frozenset(
    {
        "tokens",
        "seq_len",
        "minutes",
        "peak_vram_mb",
        "dataset_revision",
        "perplexity_before",
        "perplexity_after",
    }
)
ENVIRONMENT_KEYS = frozenset(
    {
        "gpu",
        "driver",
        "cuda",
        "python",
        "torch",
        "transformers",
        "bitsandbytes",
        "tnllm",
        "git_commit",
        "git_dirty",
        "os",
    }
)


class ResultValidationError(ValueError):
    """Raised when a result payload violates contracts/results-schema.md."""


def _has_missing_reason(missing: Mapping[str, str], field_path: str) -> bool:
    """Return True if field_path or any of its dot-separated ancestors is in missing."""
    parts = field_path.split(".")
    for i in range(len(parts), 0, -1):
        candidate = ".".join(parts[:i])
        if candidate in missing:
            return True
    return False


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _check_exact_keys(
    mapping: Any,
    expected: frozenset[str],
    path: str,
) -> Mapping[str, Any]:
    if not isinstance(mapping, Mapping):
        raise ResultValidationError(
            f"{path}: expected a mapping, got {type(mapping).__name__}"
        )
    keys = set(mapping.keys())
    unknown = sorted(keys - expected)
    if unknown:
        raise ResultValidationError(f"{path}: unknown field(s): {', '.join(unknown)}")
    absent = sorted(expected - keys)
    if absent:
        raise ResultValidationError(f"{path}: missing required field(s): {', '.join(absent)}")
    return mapping


def _validate_value_or_missing(
    value: Any,
    path: str,
    missing: Mapping[str, str],
    predicate: Any,
    expected_desc: str,
) -> None:
    if value is None:
        if not _has_missing_reason(missing, path):
            raise ResultValidationError(
                f"{path}: value is null without an explanation in 'missing'"
            )
        return
    if not predicate(value):
        raise ResultValidationError(
            f"{path}: expected {expected_desc}, got {type(value).__name__}"
        )


def validate_result(data: Any) -> dict[str, Any]:
    """Validate a result dictionary against contracts/results-schema.md (schema v1)."""
    root = _check_exact_keys(data, TOP_LEVEL_KEYS, "result")

    missing_raw = root["missing"]
    if not isinstance(missing_raw, Mapping):
        raise ResultValidationError("missing: must be a mapping of field paths to reasons")
    for k, v in missing_raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ResultValidationError("missing: keys must be non-empty strings")
        if not isinstance(v, str) or not v.strip():
            raise ResultValidationError(
                f"missing[{k!r}]: reason must be a non-empty string"
            )
    missing: Mapping[str, str] = missing_raw

    if not _is_int(root["schema_version"]) or root["schema_version"] != SUPPORTED_RESULT_SCHEMA_VERSION:
        raise ResultValidationError(
            f"schema_version: expected {SUPPORTED_RESULT_SCHEMA_VERSION}, "
            f"got {root['schema_version']!r}"
        )

    if not isinstance(root["experiment"], str) or not root["experiment"].strip():
        raise ResultValidationError("experiment: must be a non-empty string")
    if not _is_int(root["seed"]):
        raise ResultValidationError("seed: must be an integer")
    if not isinstance(root["started_at"], str) or not root["started_at"].strip():
        raise ResultValidationError("started_at: must be a non-empty ISO-8601 string")
    _validate_value_or_missing(
        root["duration_s"], "duration_s", missing, _is_number, "a number"
    )

    # variant
    variant = _check_exact_keys(root["variant"], VARIANT_KEYS, "variant")
    if not isinstance(variant["kind"], str) or not variant["kind"].strip():
        raise ResultValidationError("variant.kind: must be a non-empty string")
    if not isinstance(variant["label"], str) or not variant["label"].strip():
        raise ResultValidationError("variant.label: must be a non-empty string")
    if not isinstance(variant["params"], Mapping):
        raise ResultValidationError("variant.params: must be a mapping")

    # model
    model = _check_exact_keys(root["model"], MODEL_KEYS, "model")
    for field_name in ("id", "revision", "license", "dtype"):
        if not isinstance(model[field_name], str) or not model[field_name].strip():
            raise ResultValidationError(f"model.{field_name}: must be a non-empty string")

    # size
    if root["size"] is None:
        if not _has_missing_reason(missing, "size"):
            raise ResultValidationError("size: value is null without an explanation in 'missing'")
    else:
        size = _check_exact_keys(root["size"], SIZE_KEYS, "size")
        for int_field in (
            "params_total",
            "params_compressed_layers_before",
            "params_compressed_layers_after",
            "weight_bytes",
        ):
            _validate_value_or_missing(
                size[int_field], f"size.{int_field}", missing, _is_int, "an integer"
            )
        _validate_value_or_missing(
            size["compression_ratio_vs_dense"],
            "size.compression_ratio_vs_dense",
            missing,
            _is_number,
            "a number",
        )
        per_layer = size["per_layer"]
        if per_layer is None:
            if not _has_missing_reason(missing, "size.per_layer"):
                raise ResultValidationError(
                    "size.per_layer: value is null without an explanation in 'missing'"
                )
        else:
            if not isinstance(per_layer, list):
                raise ResultValidationError("size.per_layer: must be a list")
            for idx, entry in enumerate(per_layer):
                layer_path = f"size.per_layer[{idx}]"
                layer = _check_exact_keys(entry, PER_LAYER_KEYS, layer_path)
                if not isinstance(layer["name"], str) or not layer["name"].strip():
                    raise ResultValidationError(f"{layer_path}.name: must be a non-empty string")
                for int_f in ("before", "after", "bond_dim"):
                    if not _is_int(layer[int_f]):
                        raise ResultValidationError(f"{layer_path}.{int_f}: must be an integer")
                padding = layer["padding"]
                if (
                    not isinstance(padding, list)
                    or len(padding) != 2
                    or not all(_is_int(x) for x in padding)
                ):
                    raise ResultValidationError(
                        f"{layer_path}.padding: must be a list of 2 integers"
                    )

    # quality
    if root["quality"] is None:
        if not _has_missing_reason(missing, "quality"):
            raise ResultValidationError(
                "quality: value is null without an explanation in 'missing'"
            )
    else:
        quality = _check_exact_keys(root["quality"], QUALITY_KEYS, "quality")
        if quality["perplexity"] is None:
            if not _has_missing_reason(missing, "quality.perplexity"):
                raise ResultValidationError(
                    "quality.perplexity: value is null without an explanation in 'missing'"
                )
        else:
            ppl = _check_exact_keys(
                quality["perplexity"], PERPLEXITY_KEYS, "quality.perplexity"
            )
            _validate_value_or_missing(
                ppl["value"], "quality.perplexity.value", missing, _is_number, "a number"
            )
            _validate_value_or_missing(
                ppl["tokens"], "quality.perplexity.tokens", missing, _is_int, "an integer"
            )
            _validate_value_or_missing(
                ppl["nll_per_byte"],
                "quality.perplexity.nll_per_byte",
                missing,
                _is_number,
                "a number",
            )

        if quality["harness"] is None:
            if not _has_missing_reason(missing, "quality.harness"):
                raise ResultValidationError(
                    "quality.harness: value is null without an explanation in 'missing'"
                )
        else:
            if not isinstance(quality["harness"], Mapping):
                raise ResultValidationError("quality.harness: must be a mapping")
            for task_name, task_metrics in quality["harness"].items():
                task_path = f"quality.harness.{task_name}"
                if task_metrics is None:
                    if not _has_missing_reason(missing, task_path):
                        raise ResultValidationError(
                            f"{task_path}: value is null without an explanation in 'missing'"
                        )
                    continue
                if not isinstance(task_metrics, Mapping):
                    raise ResultValidationError(f"{task_path}: must be a mapping")
                for metric_name, metric_val in task_metrics.items():
                    _validate_value_or_missing(
                        metric_val,
                        f"{task_path}.{metric_name}",
                        missing,
                        _is_number,
                        "a number",
                    )

    # speed
    if root["speed"] is None:
        if not _has_missing_reason(missing, "speed"):
            raise ResultValidationError(
                "speed: value is null without an explanation in 'missing'"
            )
    else:
        speed = _check_exact_keys(root["speed"], SPEED_KEYS, "speed")
        for metric_key in SPEED_KEYS:
            metric_path = f"speed.{metric_key}"
            stat = speed[metric_key]
            if stat is None:
                if not _has_missing_reason(missing, metric_path):
                    raise ResultValidationError(
                        f"{metric_path}: value is null without an explanation in 'missing'"
                    )
                continue
            stat_map = _check_exact_keys(stat, SPEED_STAT_KEYS, metric_path)
            _validate_value_or_missing(
                stat_map["median"], f"{metric_path}.median", missing, _is_number, "a number"
            )
            _validate_value_or_missing(
                stat_map["std"], f"{metric_path}.std", missing, _is_number, "a number"
            )

    # memory
    if root["memory"] is None:
        if not _has_missing_reason(missing, "memory"):
            raise ResultValidationError(
                "memory: value is null without an explanation in 'missing'"
            )
    else:
        memory = _check_exact_keys(root["memory"], MEMORY_KEYS, "memory")
        for mem_key in MEMORY_KEYS:
            _validate_value_or_missing(
                memory[mem_key], f"memory.{mem_key}", missing, _is_number, "a number"
            )

    # heal (legitimately null when healing was not run)
    if root["heal"] is not None:
        heal = _check_exact_keys(root["heal"], HEAL_KEYS, "heal")
        _validate_value_or_missing(heal["tokens"], "heal.tokens", missing, _is_int, "an integer")
        _validate_value_or_missing(heal["seq_len"], "heal.seq_len", missing, _is_int, "an integer")
        for num_field in (
            "minutes",
            "peak_vram_mb",
            "perplexity_before",
            "perplexity_after",
        ):
            _validate_value_or_missing(
                heal[num_field], f"heal.{num_field}", missing, _is_number, "a number"
            )
        _validate_value_or_missing(
            heal["dataset_revision"],
            "heal.dataset_revision",
            missing,
            lambda v: isinstance(v, str) and bool(v.strip()),
            "a non-empty string",
        )

    # environment
    env = _check_exact_keys(root["environment"], ENVIRONMENT_KEYS, "environment")
    for env_str_field in (
        "gpu",
        "driver",
        "cuda",
        "python",
        "torch",
        "transformers",
        "bitsandbytes",
        "tnllm",
        "git_commit",
        "os",
    ):
        _validate_value_or_missing(
            env[env_str_field],
            f"environment.{env_str_field}",
            missing,
            lambda v: isinstance(v, str) and bool(v.strip()),
            "a non-empty string",
        )
    if not isinstance(env["git_dirty"], bool):
        raise ResultValidationError("environment.git_dirty: must be a boolean")

    return dict(root)


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _strip_readme_results_block(text: str) -> str:
    normalized = text.replace("\r\n", "\n")
    return _README_RESULTS_RE.sub(
        f"{README_RESULTS_START}\n<GENERATED>\n{README_RESULTS_END}",
        normalized,
    )


def _is_readme_only_results_change(repo_root: Path) -> bool:
    head_readme = _run_git(["show", "HEAD:README.md"], repo_root)
    readme_path = repo_root / "README.md"
    if head_readme is None or not readme_path.exists():
        return False
    current_readme = readme_path.read_text(encoding="utf-8")
    if README_RESULTS_START not in head_readme or README_RESULTS_END not in head_readme:
        return False
    if README_RESULTS_START not in current_readme or README_RESULTS_END not in current_readme:
        return False
    return _strip_readme_results_block(head_readme) == _strip_readme_results_block(
        current_readme
    )


def _is_pipeline_output_path(rel_path: str, repo_root: Path) -> bool:
    normalized = rel_path.replace("\\", "/")
    if any(normalized.startswith(prefix) for prefix in PIPELINE_OUTPUT_PREFIXES):
        return True
    if normalized in PIPELINE_OUTPUT_FILES:
        return True
    if normalized == "README.md":
        return _is_readme_only_results_change(repo_root)
    return False


def get_git_commit(repo_root: str | Path | None = None) -> str | None:
    """Return the current HEAD commit SHA, or None if not in a git repository."""
    cwd = Path(repo_root) if repo_root is not None else Path.cwd()
    out = _run_git(["rev-parse", "HEAD"], cwd)
    if out is None:
        return None
    sha = out.strip()
    return sha or None


def is_git_dirty(repo_root: str | Path | None = None) -> bool:
    """Return True if tracked files outside pipeline outputs have uncommitted changes.

    Per contracts/results-schema.md and analysis.md (A1), changes in tracked files
    under ``results/``, ``docs/figures/``, ``docs/resultados.md``, and inside the
    generated ``<!-- results:start -->...<!-- results:end -->`` block of ``README.md``
    are ignored.
    """
    cwd = Path(repo_root) if repo_root is not None else Path.cwd()
    top = _run_git(["rev-parse", "--show-toplevel"], cwd)
    if top is None:
        return True
    root = Path(top.strip())

    # Inspect tracked files only (-uno)
    porcelain = _run_git(["status", "--porcelain", "-uno"], root)
    if porcelain is None:
        return True

    for line in porcelain.splitlines():
        if not line.strip():
            continue
        # Porcelain format: XY <path> or XY <old> -> <new>
        path_part = line[3:].strip()
        if " -> " in path_part:
            old_path, new_path = path_part.split(" -> ", 1)
            paths = [old_path.strip('"'), new_path.strip('"')]
        else:
            paths = [path_part.strip('"')]
        for rel_path in paths:
            if not _is_pipeline_output_path(rel_path, root):
                return True
    return False


def _query_nvidia_driver() -> str | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    first_line = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
    return first_line or None


def collect_environment(
    repo_root: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Collect runtime environment metadata and any missing-field explanations."""
    missing: dict[str, str] = {}

    if torch.cuda.is_available():
        gpu: str | None = torch.cuda.get_device_name(0)
        cuda: str | None = torch.version.cuda
        driver = _query_nvidia_driver()
        if driver is None:
            missing["environment.driver"] = "nvidia-smi unavailable"
    else:
        gpu = None
        cuda = None
        driver = None
        missing["environment.gpu"] = "CUDA not available"
        missing["environment.cuda"] = "CUDA not available"
        missing["environment.driver"] = "CUDA not available"

    try:
        import bitsandbytes  # type: ignore[import-untyped]

        bnb_version: str | None = getattr(bitsandbytes, "__version__", None)
    except Exception:
        bnb_version = None
    if bnb_version is None:
        missing["environment.bitsandbytes"] = "bitsandbytes not installed"

    try:
        tnllm_version = importlib.metadata.version("tnllm")
    except importlib.metadata.PackageNotFoundError:
        tnllm_version = "0.1.0"

    git_commit = get_git_commit(repo_root)
    if git_commit is None:
        missing["environment.git_commit"] = "not a git repository"

    env = {
        "gpu": gpu,
        "driver": driver,
        "cuda": cuda,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "bitsandbytes": bnb_version,
        "tnllm": tnllm_version,
        "git_commit": git_commit,
        "git_dirty": is_git_dirty(repo_root),
        "os": f"{platform.system()}-{platform.release()}",
    }
    return env, missing


def write_result(result: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and write a result JSON file (UTF-8, LF, sorted keys)."""
    validated = validate_result(result)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(validated, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
    return out_path


def read_result(path: str | Path) -> dict[str, Any]:
    """Read and validate a result JSON file."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return validate_result(raw)
