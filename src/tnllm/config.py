"""Strict YAML experiment configuration loader and validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


SUPPORTED_SCHEMA_VERSION = 1
VALID_DTYPES = frozenset({"bfloat16", "float16", "float32"})
VALID_VARIANT_KINDS = frozenset({"dense", "mpo", "int8", "nf4", "svd_flat"})
VALID_QUANTIZE_REMAINING = frozenset({"none", "nf4"})


class ConfigError(ValueError):
    """Raised when an experiment configuration violates the schema contract."""


@dataclass(frozen=True)
class ModelConfig:
    id: str
    revision: str
    license: str
    dtype: str


@dataclass(frozen=True)
class VariantConfig:
    kind: str
    label: str
    targets: tuple[str, ...] = ()
    bond_dim: int | dict[str, int] | None = None
    factors: int | None = None
    heal: str | None = None
    quantize_remaining: str = "none"
    match_bytes_of: str | None = None


@dataclass(frozen=True)
class PerplexityConfig:
    dataset: str
    config: str | None
    revision: str
    split_rule: str
    max_tokens: int
    context: int
    stride: int


@dataclass(frozen=True)
class HarnessConfig:
    repo_commit: str
    tasks: tuple[str, ...]
    limit: int | None


@dataclass(frozen=True)
class SpeedConfig:
    context: int
    new_tokens: int
    warmup: int
    repeats: int


@dataclass(frozen=True)
class EvaluationConfig:
    perplexity: PerplexityConfig
    harness: HarnessConfig
    speed: SpeedConfig


@dataclass(frozen=True)
class HealConfig:
    id: str
    tokens: int
    seq_len: int
    lr: float
    max_minutes: float


@dataclass(frozen=True)
class ResourcesConfig:
    min_free_ram_mb: float
    min_free_vram_mb: float


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int
    name: str
    seed: int
    model: ModelConfig
    variants: tuple[VariantConfig, ...]
    evaluation: EvaluationConfig
    heal: tuple[HealConfig, ...] = field(default_factory=tuple)
    resources: ResourcesConfig = field(
        default_factory=lambda: ResourcesConfig(min_free_ram_mb=0.0, min_free_vram_mb=0.0)
    )


def _check_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
    return value


def _check_keys(
    mapping: Mapping[str, Any],
    required: set[str],
    optional: set[str],
    path: str,
) -> None:
    keys = set(mapping.keys())
    unknown = sorted(keys - required - optional)
    if unknown:
        raise ConfigError(f"{path}: unknown field(s): {', '.join(unknown)}")
    missing = sorted(required - keys)
    if missing:
        raise ConfigError(f"{path}: missing required field(s): {', '.join(missing)}")


def _require_non_empty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{path}: must be a non-empty string")
    return value


def _require_int(value: Any, path: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: must be an integer")
    if min_value is not None and value < min_value:
        raise ConfigError(f"{path}: must be >= {min_value}, got {value}")
    return value


def _require_number(
    value: Any,
    path: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}: must be a number")
    num = float(value)
    if strictly_positive and num <= 0:
        raise ConfigError(f"{path}: must be > 0, got {num}")
    if min_value is not None and num < min_value:
        raise ConfigError(f"{path}: must be >= {min_value}, got {num}")
    return num


def _parse_model(raw: Any) -> ModelConfig:
    m = _check_mapping(raw, "model")
    _check_keys(m, {"id", "revision", "license", "dtype"}, set(), "model")
    model_id = _require_non_empty_str(m["id"], "model.id")
    revision = _require_non_empty_str(m["revision"], "model.revision")
    license_id = _require_non_empty_str(m["license"], "model.license")
    dtype = _require_non_empty_str(m["dtype"], "model.dtype")
    if dtype not in VALID_DTYPES:
        raise ConfigError(
            f"model.dtype: invalid dtype {dtype!r}; expected one of {sorted(VALID_DTYPES)}"
        )
    return ModelConfig(id=model_id, revision=revision, license=license_id, dtype=dtype)


def _parse_heal(raw: Any) -> tuple[HealConfig, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ConfigError(f"heal: expected a list, got {type(raw).__name__}")
    result: list[HealConfig] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw):
        path = f"heal[{idx}]"
        m = _check_mapping(item, path)
        _check_keys(m, {"id", "tokens", "seq_len", "lr", "max_minutes"}, set(), path)
        heal_id = _require_non_empty_str(m["id"], f"{path}.id")
        if heal_id in seen_ids:
            raise ConfigError(f"{path}.id: duplicate heal id {heal_id!r}")
        seen_ids.add(heal_id)
        result.append(
            HealConfig(
                id=heal_id,
                tokens=_require_int(m["tokens"], f"{path}.tokens", min_value=1),
                seq_len=_require_int(m["seq_len"], f"{path}.seq_len", min_value=1),
                lr=_require_number(m["lr"], f"{path}.lr", strictly_positive=True),
                max_minutes=_require_number(
                    m["max_minutes"], f"{path}.max_minutes", strictly_positive=True
                ),
            )
        )
    return tuple(result)


def _default_variant_label(
    kind: str,
    idx: int,
    bond_dim: int | dict[str, int] | None,
    heal: str | None,
    quantize_remaining: str,
    match_bytes_of: str | None,
) -> str:
    if kind == "mpo":
        chi_part = f"chi{bond_dim}" if isinstance(bond_dim, int) else f"chi-map-{idx}"
        parts = ["mpo", chi_part]
        if quantize_remaining != "none":
            parts.append(quantize_remaining)
        if heal is not None:
            parts.append(f"heal-{heal}")
        return "-".join(parts)
    if kind == "svd_flat":
        suffix = (match_bytes_of or str(idx)).replace("[", "-").replace("]", "")
        return f"svd_flat-{suffix}"
    return kind


def _parse_variants(raw: Any, heal_ids: set[str]) -> tuple[VariantConfig, ...]:
    if not isinstance(raw, list) or not raw:
        raise ConfigError("variants: must be a non-empty list")
    variants: list[VariantConfig] = []
    seen_labels: set[str] = set()
    for idx, item in enumerate(raw):
        path = f"variants[{idx}]"
        m = _check_mapping(item, path)
        if "kind" not in m:
            raise ConfigError(f"{path}: missing required field 'kind'")
        kind = _require_non_empty_str(m["kind"], f"{path}.kind")
        if kind not in VALID_VARIANT_KINDS:
            raise ConfigError(
                f"{path}.kind: invalid kind {kind!r}; expected one of {sorted(VALID_VARIANT_KINDS)}"
            )

        targets: tuple[str, ...] = ()
        bond_dim: int | dict[str, int] | None = None
        factors: int | None = None
        heal: str | None = None
        quantize_remaining = "none"
        match_bytes_of: str | None = None

        if kind in {"dense", "int8", "nf4"}:
            _check_keys(m, {"kind"}, {"label"}, path)
        elif kind == "mpo":
            _check_keys(
                m,
                {"kind", "targets", "bond_dim", "factors"},
                {"heal", "quantize_remaining", "label"},
                path,
            )
            raw_targets = m["targets"]
            if not isinstance(raw_targets, list) or not raw_targets:
                raise ConfigError(f"{path}.targets: must be a non-empty list of strings")
            targets = tuple(
                _require_non_empty_str(t, f"{path}.targets[{t_idx}]")
                for t_idx, t in enumerate(raw_targets)
            )
            raw_bd = m["bond_dim"]
            if isinstance(raw_bd, Mapping):
                if not raw_bd:
                    raise ConfigError(f"{path}.bond_dim: mapping must not be empty")
                bond_dim = {
                    _require_non_empty_str(k, f"{path}.bond_dim key"): _require_int(
                        v, f"{path}.bond_dim[{k!r}]", min_value=1
                    )
                    for k, v in raw_bd.items()
                }
            else:
                bond_dim = _require_int(raw_bd, f"{path}.bond_dim", min_value=1)
            factors = _require_int(m["factors"], f"{path}.factors", min_value=1)
            if "heal" in m and m["heal"] is not None:
                heal = _require_non_empty_str(m["heal"], f"{path}.heal")
                if heal not in heal_ids:
                    raise ConfigError(
                        f"{path}.heal: references unknown heal id {heal!r}"
                    )
            if "quantize_remaining" in m and m["quantize_remaining"] is not None:
                quantize_remaining = _require_non_empty_str(
                    m["quantize_remaining"], f"{path}.quantize_remaining"
                )
                if quantize_remaining not in VALID_QUANTIZE_REMAINING:
                    raise ConfigError(
                        f"{path}.quantize_remaining: invalid value {quantize_remaining!r}; "
                        f"expected one of {sorted(VALID_QUANTIZE_REMAINING)}"
                    )
        elif kind == "svd_flat":
            _check_keys(m, {"kind", "match_bytes_of"}, {"label"}, path)
            match_bytes_of = _require_non_empty_str(
                m["match_bytes_of"], f"{path}.match_bytes_of"
            )

        if "label" in m and m["label"] is not None:
            label = _require_non_empty_str(m["label"], f"{path}.label")
        else:
            label = _default_variant_label(
                kind, idx, bond_dim, heal, quantize_remaining, match_bytes_of
            )
        if label in seen_labels:
            raise ConfigError(f"{path}: duplicate variant label {label!r}")
        seen_labels.add(label)

        variants.append(
            VariantConfig(
                kind=kind,
                label=label,
                targets=targets,
                bond_dim=bond_dim,
                factors=factors,
                heal=heal,
                quantize_remaining=quantize_remaining,
                match_bytes_of=match_bytes_of,
            )
        )
    return tuple(variants)


def _parse_evaluation(raw: Any) -> EvaluationConfig:
    e = _check_mapping(raw, "evaluation")
    _check_keys(e, {"perplexity", "harness", "speed"}, set(), "evaluation")

    p = _check_mapping(e["perplexity"], "evaluation.perplexity")
    _check_keys(
        p,
        {"dataset", "revision", "split_rule", "max_tokens", "context", "stride"},
        {"config"},
        "evaluation.perplexity",
    )
    ppl_config = (
        None
        if p.get("config") is None
        else _require_non_empty_str(p["config"], "evaluation.perplexity.config")
    )
    context = _require_int(p["context"], "evaluation.perplexity.context", min_value=2)
    stride = _require_int(p["stride"], "evaluation.perplexity.stride", min_value=1)
    if stride > context:
        raise ConfigError(
            f"evaluation.perplexity.stride ({stride}) must be <= context ({context})"
        )
    perplexity = PerplexityConfig(
        dataset=_require_non_empty_str(p["dataset"], "evaluation.perplexity.dataset"),
        config=ppl_config,
        revision=_require_non_empty_str(p["revision"], "evaluation.perplexity.revision"),
        split_rule=_require_non_empty_str(
            p["split_rule"], "evaluation.perplexity.split_rule"
        ),
        max_tokens=_require_int(
            p["max_tokens"], "evaluation.perplexity.max_tokens", min_value=1
        ),
        context=context,
        stride=stride,
    )

    h = _check_mapping(e["harness"], "evaluation.harness")
    _check_keys(h, {"repo_commit", "tasks"}, {"limit"}, "evaluation.harness")
    raw_tasks = h["tasks"]
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ConfigError("evaluation.harness.tasks: must be a non-empty list of strings")
    tasks = tuple(
        _require_non_empty_str(t, f"evaluation.harness.tasks[{i}]")
        for i, t in enumerate(raw_tasks)
    )
    limit = (
        None
        if h.get("limit") is None
        else _require_int(h["limit"], "evaluation.harness.limit", min_value=1)
    )
    harness = HarnessConfig(
        repo_commit=_require_non_empty_str(
            h["repo_commit"], "evaluation.harness.repo_commit"
        ),
        tasks=tasks,
        limit=limit,
    )

    s = _check_mapping(e["speed"], "evaluation.speed")
    _check_keys(
        s, {"context", "new_tokens", "warmup", "repeats"}, set(), "evaluation.speed"
    )
    speed = SpeedConfig(
        context=_require_int(s["context"], "evaluation.speed.context", min_value=1),
        new_tokens=_require_int(
            s["new_tokens"], "evaluation.speed.new_tokens", min_value=1
        ),
        warmup=_require_int(s["warmup"], "evaluation.speed.warmup", min_value=0),
        repeats=_require_int(s["repeats"], "evaluation.speed.repeats", min_value=1),
    )

    return EvaluationConfig(perplexity=perplexity, harness=harness, speed=speed)


def _parse_resources(raw: Any) -> ResourcesConfig:
    r = _check_mapping(raw, "resources")
    _check_keys(r, {"min_free_ram_mb", "min_free_vram_mb"}, set(), "resources")
    return ResourcesConfig(
        min_free_ram_mb=_require_number(
            r["min_free_ram_mb"], "resources.min_free_ram_mb", min_value=0.0
        ),
        min_free_vram_mb=_require_number(
            r["min_free_vram_mb"], "resources.min_free_vram_mb", min_value=0.0
        ),
    )


def validate_config(data: Any) -> ExperimentConfig:
    """Validate a raw parsed YAML mapping against experiment-config schema v1."""
    root = _check_mapping(data, "config")
    _check_keys(
        root,
        {
            "schema_version",
            "name",
            "seed",
            "model",
            "variants",
            "evaluation",
            "resources",
        },
        {"heal"},
        "config",
    )

    schema_version = _require_int(root["schema_version"], "schema_version")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ConfigError(
            f"schema_version: unsupported version {schema_version}; "
            f"expected {SUPPORTED_SCHEMA_VERSION}"
        )

    name = _require_non_empty_str(root["name"], "name")
    if "/" in name or "\\" in name or ".." in name:
        raise ConfigError(f"name: must not contain path separators or '..': {name!r}")

    seed = _require_int(root["seed"], "seed")
    model = _parse_model(root["model"])
    heal = _parse_heal(root.get("heal"))
    heal_ids = {h.id for h in heal}
    variants = _parse_variants(root["variants"], heal_ids)
    evaluation = _parse_evaluation(root["evaluation"])
    resources = _parse_resources(root["resources"])

    return ExperimentConfig(
        schema_version=schema_version,
        name=name,
        seed=seed,
        model=model,
        variants=variants,
        evaluation=evaluation,
        heal=heal,
        resources=resources,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and strictly validate a UTF-8 YAML experiment configuration file."""
    cfg_path = Path(path)
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"failed to read config file {cfg_path}: {exc}") from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {cfg_path}: {exc}") from exc

    return validate_config(raw)
