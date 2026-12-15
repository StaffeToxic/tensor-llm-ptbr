"""Command-line entry point for tnllm."""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import re
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import psutil


_SPLIT_RULE_RE = re.compile(
    r"^\s*hash\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*%\s*(\d+)\s*(==|!=)\s*(\d+)\s*$"
)
_MPO_INDEX_RE = re.compile(r"^mpo\[(\d+)\]$")


class PortugueseParser(argparse.ArgumentParser):
    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "uso:", 1)

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: comando ou argumentos inválidos. Use --help.\n")


def _torch_dtype(name: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"dtype não suportado: {name!r}")
    return mapping[name]


def _default_device() -> str:
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _process_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024**2)


def _reset_vram_peak(device: str) -> None:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: str) -> float:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / (1024**2)
    return 0.0


def _cleanup_memory(device: str) -> None:
    import torch

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _matches_split_rule(row: dict[str, Any], split_rule: str) -> bool:
    match = _SPLIT_RULE_RE.match(split_rule)
    if not match:
        raise ValueError(f"split_rule não suportada: {split_rule!r}")
    field_name, mod_str, op, rem_str = match.groups()
    mod = int(mod_str)
    rem = int(rem_str)
    raw_val = str(row.get(field_name, ""))
    digest = hashlib.sha256(raw_val.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % mod
    return (bucket == rem) if op == "==" else (bucket != rem)


def _resolve_parquet_repo_files(dataset: str, config: str, revision: str) -> list[str] | None:
    import requests

    try:
        resp = requests.get(
            "https://datasets-server.huggingface.co/parquet",
            params={"dataset": dataset, "config": config, "split": "train"},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        files = resp.json().get("parquet_files", [])
        if not files:
            return None
        n_shards = len(files)
        return [
            f"{config}/train-{i:05d}-of-{n_shards:05d}.parquet"
            for i in range(n_shards)
        ]
    except Exception:
        return None


def _stream_perplexity_texts(ppl_cfg: Any, *, complement: bool = False) -> Iterable[str]:
    def _accept(row: dict[str, Any]) -> bool:
        matched = _matches_split_rule(row, ppl_cfg.split_rule)
        return (not matched) if complement else matched

    if ppl_cfg.config:
        shard_paths = _resolve_parquet_repo_files(
            ppl_cfg.dataset, ppl_cfg.config, ppl_cfg.revision
        )
        if shard_paths:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            for shard in shard_paths:
                local_parquet = hf_hub_download(
                    repo_id=ppl_cfg.dataset,
                    filename=shard,
                    revision=ppl_cfg.revision,
                    repo_type="dataset",
                )
                pf = pq.ParquetFile(local_parquet)
                cols = [c for c in ("title", "text") if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=64, columns=cols):
                    for row in batch.to_pylist():
                        if _accept(row):
                            text = row.get("text")
                            if isinstance(text, str) and text.strip():
                                yield text
            return

    from datasets import load_dataset

    ds = load_dataset(
        ppl_cfg.dataset,
        ppl_cfg.config,
        revision=ppl_cfg.revision,
        split="train",
        streaming=True,
    )
    for row in ds:
        if _accept(row):
            text = row.get("text")
            if isinstance(text, str) and text.strip():
                yield text


def _load_source_model_and_tokenizer(cfg: Any, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _torch_dtype(cfg.model.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.id,
        revision=cfg.model.revision,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.id,
        revision=cfg.model.revision,
        dtype=dtype,
        use_safetensors=True,
    )
    model = model.to(device)
    model.eval()
    return model, tokenizer


def _find_variant(cfg: Any, label: str):
    for variant in cfg.variants:
        if variant.label == label:
            return variant
    available = ", ".join(v.label for v in cfg.variants)
    raise ValueError(f"variante {label!r} não encontrada; disponíveis: {available}")


def _resolve_match_bytes_ref(
    match_ref: str,
    cfg: Any,
    recorded_bytes: dict[str, int],
    recorded_targets: dict[str, tuple[str, ...]],
) -> tuple[int, tuple[str, ...]]:
    mpo_variants = [v for v in cfg.variants if v.kind == "mpo"]
    idx_match = _MPO_INDEX_RE.match(match_ref.strip())
    if idx_match:
        idx = int(idx_match.group(1))
        if idx >= len(mpo_variants):
            raise ValueError(f"match_bytes_of={match_ref!r} fora do intervalo de variantes MPO")
        ref_label = mpo_variants[idx].label
    else:
        ref_label = match_ref.strip()

    if ref_label not in recorded_bytes:
        raise ValueError(
            f"variante de referência {ref_label!r} (de match_bytes_of={match_ref!r}) "
            "ainda não foi executada; execute-a antes da SVD plana."
        )
    return recorded_bytes[ref_label], recorded_targets[ref_label]


def _variant_params(variant: Any) -> dict[str, Any]:
    if variant.kind == "mpo":
        return {
            "bond_dim": variant.bond_dim,
            "factors": variant.factors,
            "targets": list(variant.targets),
            "quantize_remaining": variant.quantize_remaining,
        }
    if variant.kind == "svd_flat":
        return {"match_bytes_of": variant.match_bytes_of}
    return {}


def _sanitize_per_layer(raw_layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": str(layer["name"]),
            "before": int(layer["before"]),
            "after": int(layer["after"]),
            "bond_dim": int(layer["bond_dim"]),
            "padding": [int(layer["padding"][0]), int(layer["padding"][1])],
        }
        for layer in raw_layers
    ]


def _build_variant_model(
    cfg: Any,
    variant: Any,
    *,
    device: str,
    recorded_bytes: dict[str, int],
    recorded_targets: dict[str, tuple[str, ...]],
    checkpoint_dir: Path | None = None,
    save_checkpoint_to: Path | None = None,
):
    from tnllm.baselines.quant_bnb import quantize_int8, quantize_nf4
    from tnllm.baselines.svd_flat import compress_svd_flat
    from tnllm.checkpoint import load_compressed, save_compressed
    from tnllm.compress import CompressionSpec, compress, weight_bytes
    from transformers import AutoTokenizer

    _reset_vram_peak(device)

    if checkpoint_dir is not None:
        model = load_compressed(checkpoint_dir, device=device)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
        compress_peak_vram = _peak_vram_mb(device)
        return model, tokenizer, None, compress_peak_vram

    model, tokenizer = _load_source_model_and_tokenizer(cfg, device)
    report: dict[str, Any] | None = None

    if variant.kind == "dense":
        pass
    elif variant.kind == "mpo":
        spec = CompressionSpec(
            targets=variant.targets,
            bond_dim=variant.bond_dim,
            factors=variant.factors,
            min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
            min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
        )
        model = compress(model, spec)
        report = dict(model.compression_report)
        if variant.quantize_remaining == "nf4":
            model = quantize_nf4(
                model,
                compute_dtype=_torch_dtype(cfg.model.dtype),
                device=device,
                min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
                min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
            )
            report["weight_bytes"] = weight_bytes(model)
        if save_checkpoint_to is not None and variant.quantize_remaining == "none":
            save_compressed(
                model,
                save_checkpoint_to,
                tokenizer=tokenizer,
                source={
                    "id": cfg.model.id,
                    "revision": cfg.model.revision,
                    "license": cfg.model.license,
                },
                results_ref=f"results/{cfg.name}/{variant.label}.json",
            )
    elif variant.kind == "int8":
        model = quantize_int8(
            model,
            device=device,
            min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
            min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
        )
        report = dict(model.compression_report)
    elif variant.kind == "nf4":
        model = quantize_nf4(
            model,
            compute_dtype=_torch_dtype(cfg.model.dtype),
            device=device,
            min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
            min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
        )
        report = dict(model.compression_report)
    elif variant.kind == "svd_flat":
        target_bytes, ref_targets = _resolve_match_bytes_ref(
            variant.match_bytes_of, cfg, recorded_bytes, recorded_targets
        )
        model = compress_svd_flat(
            model,
            targets=ref_targets,
            target_weight_bytes=target_bytes,
            min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
            min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
        )
        report = dict(model.compression_report)
    else:
        raise ValueError(f"tipo de variante não suportado: {variant.kind!r}")

    compress_peak_vram = _peak_vram_mb(device)
    return model, tokenizer, report, compress_peak_vram


def _evaluate_variants(
    cfg: Any,
    variants: list[Any],
    *,
    results_dir: Path,
    pilot: bool = False,
    device: str | None = None,
    checkpoint_dir: Path | None = None,
    models_dir: Path | None = None,
    save_checkpoints: bool = False,
    text_provider: Any | None = None,
    harness_runner: Any | None = None,
) -> list[Path]:
    import torch

    from tnllm.compress import weight_bytes
    from tnllm.evaluate.harness import run_harness
    from tnllm.evaluate.perplexity import evaluate_perplexity
    from tnllm.evaluate.speed import measure_speed
    from tnllm.resources import MIB, require_memory
    from tnllm.results import collect_environment, write_result

    dev = device or _default_device()
    require_memory(
        ram_bytes=int(cfg.resources.min_free_ram_mb) * MIB,
        vram_bytes=(int(cfg.resources.min_free_vram_mb) * MIB) if dev.startswith("cuda") else 0,
        device=torch.device(dev) if dev.startswith("cuda") else None,
    )

    torch.manual_seed(cfg.seed)
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    env, env_missing = collect_environment()

    recorded_bytes: dict[str, int] = {}
    recorded_targets: dict[str, tuple[str, ...]] = {}
    dense_bytes: int | None = None
    written: list[Path] = []

    ppl_max_tokens = (
        min(cfg.evaluation.perplexity.max_tokens, 10000)
        if pilot
        else cfg.evaluation.perplexity.max_tokens
    )
    get_texts = text_provider or _stream_perplexity_texts
    run_harness_fn = harness_runner or run_harness
    cached_texts: list[str] | None = None

    def _collect_texts_once(tok: Any) -> list[str]:
        nonlocal cached_texts
        if cached_texts is not None:
            return cached_texts
        collected: list[str] = []
        tok_count = 0
        for text in get_texts(cfg.evaluation.perplexity):
            collected.append(text)
            tok_count += len(tok.encode(text, add_special_tokens=False))
            if tok_count >= ppl_max_tokens:
                break
        cached_texts = collected
        return cached_texts

    for variant in variants:
        started_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        t_start = time.perf_counter()
        peak_ram = _process_rss_mb()

        print(f"==> Avaliando variante '{variant.label}' ({variant.kind}) em {dev}...")

        save_ckpt_path = (
            (models_dir / cfg.name / variant.label)
            if (save_checkpoints and models_dir is not None and variant.kind == "mpo")
            else None
        )
        if save_ckpt_path is not None and save_ckpt_path.exists():
            save_ckpt_path = None

        model, tokenizer, report, compress_peak_vram = _build_variant_model(
            cfg,
            variant,
            device=dev,
            recorded_bytes=recorded_bytes,
            recorded_targets=recorded_targets,
            checkpoint_dir=checkpoint_dir if len(variants) == 1 else None,
            save_checkpoint_to=save_ckpt_path,
        )
        peak_ram = max(peak_ram, _process_rss_mb())

        w_bytes = weight_bytes(model)
        params_total = sum(p.numel() for p in model.parameters())
        recorded_bytes[variant.label] = w_bytes
        if variant.kind == "mpo":
            recorded_targets[variant.label] = tuple(variant.targets)
        if variant.kind == "dense":
            dense_bytes = w_bytes

        if report is not None:
            params_before_layers = int(report.get("params_compressed_layers_before", 0))
            params_after_layers = int(report.get("params_compressed_layers_after", 0))
            per_layer = _sanitize_per_layer(report.get("per_layer", []))
            ref_dense = dense_bytes if dense_bytes is not None else int(
                report.get("weight_bytes_before", w_bytes)
            )
            ratio = ref_dense / w_bytes if w_bytes > 0 else 1.0
        else:
            params_before_layers = 0
            params_after_layers = 0
            per_layer = []
            ratio = (dense_bytes / w_bytes) if (dense_bytes and w_bytes > 0) else 1.0

        # 1. Perplexity
        _reset_vram_peak(dev)
        ppl_res = evaluate_perplexity(
            model,
            tokenizer,
            _collect_texts_once(tokenizer),
            context=cfg.evaluation.perplexity.context,
            stride=cfg.evaluation.perplexity.stride,
            max_tokens=ppl_max_tokens,
            device=dev,
        )
        eval_peak_vram = _peak_vram_mb(dev)
        peak_ram = max(peak_ram, _process_rss_mb())

        # 2. Harness (FaQuAD-NLI)
        missing = dict(env_missing)
        prev_trust_remote: Any = None
        if harness_runner is None:
            import datasets.config as ds_config
            import lm_eval.tasks as lm_tasks

            prev_trust_remote = ds_config.HF_DATASETS_TRUST_REMOTE_CODE
            ds_config.HF_DATASETS_TRUST_REMOTE_CODE = True
            if any(t not in lm_tasks.TASK_REGISTRY for t in cfg.evaluation.harness.tasks):
                pt_dir = Path(lm_tasks.__file__).parent / "portuguese"
                if pt_dir.is_dir():
                    lm_tasks.include_path(str(pt_dir))
                if any(t not in lm_tasks.TASK_REGISTRY for t in cfg.evaluation.harness.tasks):
                    lm_tasks.initialize_tasks(verbosity="WARNING")
        try:
            harness_res: dict[str, Any] | None = run_harness_fn(
                model,
                tokenizer,
                tasks=cfg.evaluation.harness.tasks,
                limit=cfg.evaluation.harness.limit,
                pilot=pilot,
                expected_commit=cfg.evaluation.harness.repo_commit,
                batch_size=1,
                device=dev,
            )
        except Exception as exc:
            print(
                f"    Aviso: harness indisponível ({exc}); registrando quality.harness=null em missing.",
                file=sys.stderr,
            )
            harness_res = None
            missing["quality.harness"] = f"harness unavailable: {exc}"
        finally:
            if harness_runner is None:
                import datasets.config as ds_config

                ds_config.HF_DATASETS_TRUST_REMOTE_CODE = prev_trust_remote
        eval_peak_vram = max(eval_peak_vram, _peak_vram_mb(dev))
        peak_ram = max(peak_ram, _process_rss_mb())

        # 3. Speed
        speed_res = measure_speed(
            model,
            context=cfg.evaluation.speed.context,
            new_tokens=cfg.evaluation.speed.new_tokens,
            warmup=cfg.evaluation.speed.warmup,
            repeats=cfg.evaluation.speed.repeats,
            device=dev,
            seed=cfg.seed,
        )
        eval_peak_vram = max(eval_peak_vram, _peak_vram_mb(dev))
        peak_ram = max(peak_ram, _process_rss_mb())

        duration_s = round(time.perf_counter() - t_start, 3)

        result_payload: dict[str, Any] = {
            "schema_version": 1,
            "experiment": cfg.name,
            "variant": {
                "kind": variant.kind,
                "label": variant.label,
                "params": _variant_params(variant),
            },
            "model": {
                "id": cfg.model.id,
                "revision": cfg.model.revision,
                "license": cfg.model.license,
                "dtype": cfg.model.dtype,
            },
            "size": {
                "params_total": int(params_total),
                "params_compressed_layers_before": params_before_layers,
                "params_compressed_layers_after": params_after_layers,
                "weight_bytes": int(w_bytes),
                "compression_ratio_vs_dense": round(float(ratio), 6),
                "per_layer": per_layer,
            },
            "quality": {
                "perplexity": ppl_res.to_dict(),
                "harness": harness_res,
            },
            "speed": speed_res.to_dict(),
            "memory": {
                "peak_vram_mb": round(max(eval_peak_vram, compress_peak_vram), 2),
                "peak_ram_mb": round(peak_ram, 2),
                "compress_peak_vram_mb": round(compress_peak_vram, 2),
            },
            "heal": None,
            "environment": env,
            "seed": cfg.seed,
            "started_at": started_at,
            "duration_s": duration_s,
            "missing": missing,
        }

        out_path = results_dir / cfg.name / f"{variant.label}.json"
        write_result(result_payload, out_path)
        written.append(out_path)

        faquad = (harness_res or {}).get("faquad_nli", {})
        print(
            f"    bytes={w_bytes / 1e6:.2f} MB ({ratio:.2f}x) | "
            f"PPL={ppl_res.value:.2f} ({ppl_res.tokens} tok) | "
            f"FaQuAD F1={faquad.get('f1_macro', 0.0):.3f} acc={faquad.get('accuracy', 0.0):.3f} "
            f"(inv={faquad.get('invalid', 0)}/{faquad.get('n', 0)}) | "
            f"decode={speed_res.decode_tok_s.median:.1f} tok/s | "
            f"VRAM={max(eval_peak_vram, compress_peak_vram):.0f} MiB | {duration_s:.1f}s"
        )

        del model, tokenizer
        _cleanup_memory(dev)

    return written


def _cmd_resources() -> int:
    from tnllm.resources import free_ram_bytes, free_vram_bytes

    ram_bytes = free_ram_bytes()
    vram_bytes = free_vram_bytes()
    print(f"RAM disponível: {ram_bytes / 1024**2:.0f} MiB")
    if vram_bytes is None:
        print("VRAM disponível: indisponível (CUDA não detectada)")
    else:
        print(f"VRAM disponível: {vram_bytes / 1024**2:.0f} MiB")
    return 0


def _cmd_compress(args: argparse.Namespace) -> int:
    import torch

    from tnllm.checkpoint import save_compressed
    from tnllm.compress import CompressionSpec, compress
    from tnllm.config import ConfigError, load_config
    from tnllm.resources import MIB, InsufficientMemoryError, require_memory

    try:
        cfg = load_config(args.config)
        variant = _find_variant(cfg, args.variant)
        if variant.kind != "mpo":
            raise ConfigError(
                f"tnllm compress aceita apenas variantes 'mpo', mas '{variant.label}' é '{variant.kind}'."
            )
    except (ConfigError, ValueError) as exc:
        print(f"Erro de configuração: {exc}", file=sys.stderr)
        return 2

    dev = args.device or _default_device()
    try:
        require_memory(
            ram_bytes=int(cfg.resources.min_free_ram_mb) * MIB,
            vram_bytes=(int(cfg.resources.min_free_vram_mb) * MIB) if dev.startswith("cuda") else 0,
            device=torch.device(dev) if dev.startswith("cuda") else None,
        )
        model, tokenizer = _load_source_model_and_tokenizer(cfg, dev)
        spec = CompressionSpec(
            targets=variant.targets,
            bond_dim=variant.bond_dim,
            factors=variant.factors,
            min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
            min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
        )
        model = compress(model, spec)
        out_dir = Path(args.out)
        save_compressed(
            model,
            out_dir,
            tokenizer=tokenizer,
            source={
                "id": cfg.model.id,
                "revision": cfg.model.revision,
                "license": cfg.model.license,
            },
            results_ref=f"results/{cfg.name}/{variant.label}.json",
        )
        rep = model.compression_report
        print(
            f"Checkpoint MPO salvo em {out_dir}: "
            f"{len(rep['per_layer'])} camada(s), "
            f"{rep['weight_bytes_before'] / 1e6:.2f} MB -> {rep['weight_bytes'] / 1e6:.2f} MB "
            f"({rep['compression_ratio_vs_dense']:.2f}x)."
        )
        return 0
    except InsufficientMemoryError as exc:
        print(f"Recursos insuficientes: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"Erro ao comprimir: {exc}", file=sys.stderr)
        return 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from tnllm.config import ConfigError, load_config
    from tnllm.resources import InsufficientMemoryError

    try:
        cfg = load_config(args.config)
        variants = (
            [_find_variant(cfg, args.variant)]
            if args.variant
            else list(cfg.variants)
        )
    except (ConfigError, ValueError) as exc:
        print(f"Erro de configuração: {exc}", file=sys.stderr)
        return 2

    try:
        t0 = time.perf_counter()
        written = _evaluate_variants(
            cfg,
            variants,
            results_dir=Path(args.results_dir),
            pilot=bool(args.pilot),
            device=args.device,
            checkpoint_dir=Path(args.checkpoint) if args.checkpoint else None,
        )
        print(
            f"Avaliação concluída: {len(written)} resultado(s) gravado(s) em "
            f"{Path(args.results_dir) / cfg.name} ({time.perf_counter() - t0:.1f}s)."
        )
        return 0
    except InsufficientMemoryError as exc:
        print(f"Recursos insuficientes: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"Erro na avaliação: {exc}", file=sys.stderr)
        return 1


def _cmd_run(args: argparse.Namespace) -> int:
    from tnllm.config import ConfigError, load_config
    from tnllm.resources import InsufficientMemoryError

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Erro de configuração: {exc}", file=sys.stderr)
        return 2

    try:
        t0 = time.perf_counter()
        written = _evaluate_variants(
            cfg,
            list(cfg.variants),
            results_dir=Path(args.results_dir),
            pilot=bool(args.pilot),
            device=args.device,
            models_dir=Path(args.models_dir),
            save_checkpoints=bool(args.save_checkpoints),
        )
        print(
            f"Experimento '{cfg.name}' concluído: {len(written)} variante(s) avaliada(s) "
            f"em {time.perf_counter() - t0:.1f}s."
        )
        return 0
    except InsufficientMemoryError as exc:
        print(f"Recursos insuficientes: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"Erro ao executar experimento: {exc}", file=sys.stderr)
        return 1


def _find_heal_config(cfg: Any, heal_id: str):
    for h in cfg.heal:
        if h.id == heal_id:
            return h
    available = ", ".join(h.id for h in cfg.heal) or "(nenhum)"
    raise ValueError(f"bloco heal {heal_id!r} não encontrado; disponíveis: {available}")


def _cmd_heal(
    args: argparse.Namespace,
    *,
    train_text_provider: Any | None = None,
    eval_text_provider: Any | None = None,
) -> int:
    import torch

    from tnllm.checkpoint import load_compressed, save_compressed
    from tnllm.compress import CompressionSpec, compress, weight_bytes
    from tnllm.config import ConfigError, load_config
    from tnllm.heal import DataLeakageError, HealBudget, heal_model
    from tnllm.resources import MIB, InsufficientMemoryError, require_memory
    from tnllm.results import collect_environment, read_result, write_result

    try:
        cfg = load_config(args.config)
        variant = _find_variant(cfg, args.variant)
        if variant.kind != "mpo":
            raise ConfigError(
                f"tnllm heal aceita apenas variantes 'mpo', mas '{variant.label}' é '{variant.kind}'."
            )
        heal_cfg = _find_heal_config(cfg, args.heal)
    except (ConfigError, ValueError) as exc:
        print(f"Erro de configuração: {exc}", file=sys.stderr)
        return 2

    dev = args.device or _default_device()
    try:
        require_memory(
            ram_bytes=int(cfg.resources.min_free_ram_mb) * MIB,
            vram_bytes=(int(cfg.resources.min_free_vram_mb) * MIB) if dev.startswith("cuda") else 0,
            device=torch.device(dev) if dev.startswith("cuda") else None,
        )

        if args.checkpoint:
            from transformers import AutoTokenizer

            ckpt_path = Path(args.checkpoint)
            model = load_compressed(ckpt_path, device=dev)
            tokenizer = AutoTokenizer.from_pretrained(ckpt_path, local_files_only=True)
            report_dict = None
        else:
            model, tokenizer = _load_source_model_and_tokenizer(cfg, dev)
            spec = CompressionSpec(
                targets=variant.targets,
                bond_dim=variant.bond_dim,
                factors=variant.factors,
                min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
                min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
            )
            model = compress(model, spec)
            report_dict = dict(model.compression_report)

        ppl_max_tokens = (
            min(cfg.evaluation.perplexity.max_tokens, 10000)
            if args.pilot
            else cfg.evaluation.perplexity.max_tokens
        )
        eval_stream = (
            eval_text_provider(cfg.evaluation.perplexity)
            if eval_text_provider is not None
            else _stream_perplexity_texts(cfg.evaluation.perplexity, complement=False)
        )
        eval_texts: list[str] = []
        eval_tok_count = 0
        for text in eval_stream:
            eval_texts.append(text)
            eval_tok_count += len(tokenizer.encode(text, add_special_tokens=False))
            if eval_tok_count >= ppl_max_tokens:
                break

        train_stream = (
            train_text_provider(cfg.evaluation.perplexity)
            if train_text_provider is not None
            else _stream_perplexity_texts(cfg.evaluation.perplexity, complement=True)
        )

        budget = HealBudget(
            tokens=heal_cfg.tokens,
            seq_len=heal_cfg.seq_len,
            lr=heal_cfg.lr,
            max_minutes=heal_cfg.max_minutes,
            seed=cfg.seed,
        )
        heal_report = heal_model(
            model,
            tokenizer,
            train_stream,
            eval_texts,
            budget=budget,
            dataset_revision=cfg.evaluation.perplexity.revision,
            eval_context=cfg.evaluation.perplexity.context,
            eval_stride=cfg.evaluation.perplexity.stride,
            eval_max_tokens=ppl_max_tokens,
            device=dev,
            min_free_ram_mb=int(cfg.resources.min_free_ram_mb),
            min_free_vram_mb=int(cfg.resources.min_free_vram_mb),
        )

        if args.out:
            save_compressed(
                model,
                Path(args.out),
                tokenizer=tokenizer,
                source={
                    "id": cfg.model.id,
                    "revision": cfg.model.revision,
                    "license": cfg.model.license,
                },
                results_ref=f"results/{cfg.name}/{variant.label}.json",
            )

        res_path = Path(args.results_dir) / cfg.name / f"{variant.label}.json"
        if res_path.is_file():
            payload = read_result(res_path)
            payload["heal"] = heal_report.to_dict()
            if payload.get("quality") and payload["quality"].get("perplexity"):
                payload["quality"]["perplexity"]["value"] = heal_report.perplexity_after
            write_result(payload, res_path)
        else:
            env, env_missing = collect_environment()
            missing = dict(env_missing)
            missing["quality.harness"] = "not run during tnllm heal"
            missing["speed"] = "not run during tnllm heal"
            w_bytes = weight_bytes(model)
            params_total = sum(p.numel() for p in model.parameters())
            payload = {
                "schema_version": 1,
                "experiment": cfg.name,
                "variant": {
                    "kind": variant.kind,
                    "label": variant.label,
                    "params": _variant_params(variant),
                },
                "model": {
                    "id": cfg.model.id,
                    "revision": cfg.model.revision,
                    "license": cfg.model.license,
                    "dtype": cfg.model.dtype,
                },
                "size": {
                    "params_total": int(params_total),
                    "params_compressed_layers_before": int(
                        (report_dict or {}).get("params_compressed_layers_before", 0)
                    ),
                    "params_compressed_layers_after": int(
                        (report_dict or {}).get("params_compressed_layers_after", 0)
                    ),
                    "weight_bytes": int(w_bytes),
                    "compression_ratio_vs_dense": float(
                        (report_dict or {}).get("compression_ratio_vs_dense", 1.0)
                    ),
                    "per_layer": _sanitize_per_layer((report_dict or {}).get("per_layer", [])),
                },
                "quality": {
                    "perplexity": {
                        "value": heal_report.perplexity_after,
                        "tokens": eval_tok_count,
                        "nll_per_byte": None,
                    },
                    "harness": None,
                },
                "speed": None,
                "memory": {
                    "peak_vram_mb": heal_report.peak_vram_mb,
                    "peak_ram_mb": round(_process_rss_mb(), 2),
                    "compress_peak_vram_mb": 0.0,
                },
                "heal": heal_report.to_dict(),
                "environment": env,
                "seed": cfg.seed,
                "started_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "duration_s": round(heal_report.minutes * 60.0, 3),
                "missing": {
                    **missing,
                    "quality.perplexity.nll_per_byte": "not computed during tnllm heal",
                },
            }
            write_result(payload, res_path)

        print(
            f"Healing '{heal_cfg.id}' concluído em '{variant.label}': "
            f"PPL {heal_report.perplexity_before:.2f} -> {heal_report.perplexity_after:.2f} "
            f"({heal_report.tokens} tokens, {heal_report.minutes:.2f} min, "
            f"VRAM={heal_report.peak_vram_mb:.0f} MiB)."
        )
        return 0
    except InsufficientMemoryError as exc:
        print(f"Recursos insuficientes: {exc}", file=sys.stderr)
        return 3
    except DataLeakageError as exc:
        print(f"Erro de vazamento de dados: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Erro no healing: {exc}", file=sys.stderr)
        return 1


def _cmd_report(args: argparse.Namespace) -> int:
    from tnllm.report.figures import DirtyResultError, ReportError
    from tnllm.report.readme import generate_report
    from tnllm.results import ResultValidationError

    try:
        summary = generate_report(
            results_dir=Path(args.results_dir),
            figures_dir=Path(args.figures_dir),
            resultados_path=Path(args.resultados_out),
            readme_path=Path(args.readme),
            check=bool(args.check),
        )
    except ResultValidationError as exc:
        print(f"Erro de validação de resultado: {exc}", file=sys.stderr)
        return 2
    except DirtyResultError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    except ReportError as exc:
        print(f"Erro ao gerar relatório: {exc}", file=sys.stderr)
        return 1

    if args.check:
        if summary.is_up_to_date:
            print(
                f"Relatório atualizado ({len(summary.experiments)} experimento(s), "
                f"{len(summary.figures)} figura(s))."
            )
            return 0
        print("Relatório desatualizado. Arquivos divergentes ou ausentes:", file=sys.stderr)
        for path in summary.outdated:
            print(f"  - {path}", file=sys.stderr)
        return 1

    print(
        f"Relatório gerado: {len(summary.figures)} figura(s) em SVG, "
        f"{summary.resultados_path} e bloco de resultados em {summary.readme_path}."
    )
    return 0


def _build_parser() -> PortugueseParser:
    parser = PortugueseParser(
        prog="tnllm",
        description="Compressão de LLMs em português com redes tensoriais.",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true")

    subparsers = parser.add_subparsers(dest="command")

    resources_parser = subparsers.add_parser(
        "resources",
        help="Mostra a RAM e a VRAM disponíveis.",
        add_help=False,
    )
    resources_parser.add_argument("-h", "--help", action="store_true")

    compress_parser = subparsers.add_parser(
        "compress",
        help="Aplica uma variante MPO e salva o checkpoint comprimido.",
        add_help=False,
    )
    compress_parser.add_argument("-h", "--help", action="store_true")
    compress_parser.add_argument("config", nargs="?")
    compress_parser.add_argument("--variant", required=False)
    compress_parser.add_argument("--out", required=False)
    compress_parser.add_argument("--device", default=None)

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Avalia variantes de uma configuração e grava results/<nome>/<variante>.json.",
        add_help=False,
    )
    evaluate_parser.add_argument("-h", "--help", action="store_true")
    evaluate_parser.add_argument("config", nargs="?")
    evaluate_parser.add_argument("--variant", default=None)
    evaluate_parser.add_argument("--pilot", action="store_true")
    evaluate_parser.add_argument("--results-dir", default="results")
    evaluate_parser.add_argument("--checkpoint", default=None)
    evaluate_parser.add_argument("--device", default=None)

    run_parser = subparsers.add_parser(
        "run",
        help="Executa compressão e avaliação para todas as variantes da configuração.",
        add_help=False,
    )
    run_parser.add_argument("-h", "--help", action="store_true")
    run_parser.add_argument("config", nargs="?")
    run_parser.add_argument("--pilot", action="store_true")
    run_parser.add_argument("--results-dir", default="results")
    run_parser.add_argument("--models-dir", default="models")
    run_parser.add_argument("--save-checkpoints", action="store_true")
    run_parser.add_argument("--device", default=None)

    heal_parser = subparsers.add_parser(
        "heal",
        help="Executa re-treino curto (healing) nos núcleos MPO e grava bloco heal no resultado.",
        add_help=False,
    )
    heal_parser.add_argument("-h", "--help", action="store_true")
    heal_parser.add_argument("config", nargs="?")
    heal_parser.add_argument("--variant", required=False)
    heal_parser.add_argument("--heal", required=False)
    heal_parser.add_argument("--results-dir", default="results")
    heal_parser.add_argument("--checkpoint", default=None)
    heal_parser.add_argument("--out", default=None)
    heal_parser.add_argument("--pilot", action="store_true")
    heal_parser.add_argument("--device", default=None)

    report_parser = subparsers.add_parser(
        "report",
        help="Gera figuras SVG, docs/resultados.md e o bloco de resultados do README.",
        add_help=False,
    )
    report_parser.add_argument("-h", "--help", action="store_true")
    report_parser.add_argument(
        "--check",
        action="store_true",
        help="Falha se alguma figura, tabela ou bloco do README estiver desatualizado.",
    )
    report_parser.add_argument(
        "--results-dir",
        default="results",
        help="Diretório com os arquivos JSON de resultados (padrão: results).",
    )
    report_parser.add_argument(
        "--figures-dir",
        default="docs/figures",
        help="Diretório de saída das figuras SVG (padrão: docs/figures).",
    )
    report_parser.add_argument(
        "--resultados-out",
        default="docs/resultados.md",
        help="Arquivo Markdown da tabela de resultados (padrão: docs/resultados.md).",
    )
    report_parser.add_argument(
        "--readme",
        default="README.md",
        help="Arquivo README a atualizar entre os marcadores (padrão: README.md).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        if args.help:
            print(
                "Uso: tnllm <comando>\n"
                "Comandos:\n"
                "  resources  Mostra a RAM e a VRAM disponíveis.\n"
                "  compress   Comprime uma variante MPO e salva o checkpoint.\n"
                "  evaluate   Avalia variantes e grava results/<nome>/<variante>.json.\n"
                "  heal       Executa re-treino curto (healing) nos núcleos MPO.\n"
                "  run        Executa compressão e avaliação para todas as variantes.\n"
                "  report     Gera docs/figures/*.svg, docs/resultados.md e o bloco do README (--check valida)."
            )
            return 0
        parser.error("missing command")

    if args.command == "resources":
        if args.help:
            print("Uso: tnllm resources\nMostra a RAM e a VRAM disponíveis.")
            return 0
        return _cmd_resources()

    if args.command == "compress":
        if args.help:
            print(
                "Uso: tnllm compress <config.yaml> --variant <label> --out <dir> [--device DEV]\n"
                "Aplica a variante MPO e salva o checkpoint comprimido."
            )
            return 0
        if not args.config or not args.variant or not args.out:
            parser.error("compress requer <config.yaml>, --variant e --out")
        return _cmd_compress(args)

    if args.command == "evaluate":
        if args.help:
            print(
                "Uso: tnllm evaluate <config.yaml> [--variant <label>] [--pilot] "
                "[--results-dir DIR] [--checkpoint DIR] [--device DEV]\n"
                "Avalia e grava results/<nome>/<variante>.json."
            )
            return 0
        if not args.config:
            parser.error("evaluate requer <config.yaml>")
        return _cmd_evaluate(args)

    if args.command == "run":
        if args.help:
            print(
                "Uso: tnllm run <config.yaml> [--pilot] [--results-dir DIR] "
                "[--models-dir DIR] [--save-checkpoints] [--device DEV]\n"
                "Executa compressão e avaliação para todas as variantes."
            )
            return 0
        if not args.config:
            parser.error("run requer <config.yaml>")
        return _cmd_run(args)

    if args.command == "heal":
        if args.help:
            print(
                "Uso: tnllm heal <config.yaml> --variant <label> --heal <id> "
                "[--results-dir DIR] [--checkpoint DIR] [--out DIR] [--pilot] [--device DEV]\n"
                "Executa re-treino curto nos núcleos MPO e grava o bloco heal no resultado."
            )
            return 0
        if not args.config or not args.variant or not args.heal:
            parser.error("heal requer <config.yaml>, --variant e --heal")
        return _cmd_heal(args)

    if args.command == "report":
        if args.help:
            print(
                "Uso: tnllm report [--check] [--results-dir DIR] [--figures-dir DIR] "
                "[--resultados-out ARQ] [--readme ARQ]\n"
                "Gera figuras SVG, docs/resultados.md e o bloco de resultados do README."
            )
            return 0
        return _cmd_report(args)

    parser.error("unknown command")
    return 2
