"""Run the configured T012 variants, including evaluation after healing."""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tnllm.config import load_config


CLI = "from tnllm.cli import main; raise SystemExit(main())"


def run_cli(*args):
    # FaQuAD-NLI's loader opens files with the locale encoding, which breaks on Windows.
    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, "-c", CLI, *map(str, args)], check=True, env=env)


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def run_variant(config_path, cfg, variant, workspace, device):
    stage = workspace / variant.label
    stage.mkdir()
    output = stage / "evaluation"
    result_path = output / cfg.name / f"{variant.label}.json"
    flags = ("--device", device, "--results-dir", output)
    healing = None
    started = dt.datetime.now(dt.timezone.utc)
    start = time.perf_counter()

    if variant.kind == "svd_flat":
        # The CLI matches SVD to an MPO evaluated earlier in the same run.
        with config_path.open(encoding="utf-8") as file:
            pair = yaml.safe_load(file)
        labels = (variant.match_bytes_of, variant.label)
        by_label = {row["label"]: row for row in pair["variants"]}
        pair["variants"] = [by_label[label] for label in labels]
        pair_path = stage / "matched-svd.yaml"
        with pair_path.open("w", encoding="utf-8", newline="\n") as file:
            yaml.safe_dump(pair, file, sort_keys=False)
        run_cli("run", pair_path, *flags)
    else:
        checkpoint_args = ()
        if variant.heal:
            checkpoint = stage / "checkpoint"
            training = stage / "training"
            run_cli(
                "heal", config_path, "--variant", variant.label, "--heal", variant.heal,
                "--out", checkpoint, "--results-dir", training, "--device", device,
            )
            healing = read_json(training / cfg.name / f"{variant.label}.json")
            checkpoint_args = ("--checkpoint", checkpoint)
        run_cli("evaluate", config_path, "--variant", variant.label, *flags, *checkpoint_args)

    result = read_json(result_path)
    if result["environment"]["git_dirty"]:
        raise ValueError(f"Resultado de {variant.label} foi medido em árvore suja.")
    faquad = (result["quality"]["harness"] or {}).get("faquad_nli")
    if not faquad or faquad["n"] <= 20:
        raise ValueError(f"FaQuAD-NLI completo ausente em {variant.label}.")

    if healing is not None:
        if (
            not healing["heal"]
            or healing["environment"]["git_dirty"]
            or healing["environment"]["git_commit"] != result["environment"]["git_commit"]
            or healing["size"]["weight_bytes"] != result["size"]["weight_bytes"]
        ):
            raise ValueError(f"Healing e avaliação inconsistentes em {variant.label}.")
        result["heal"] = healing["heal"]
        result["size"] = healing["size"]
        for key in ("peak_ram_mb", "peak_vram_mb"):
            result["memory"][key] = max(result["memory"][key], healing["memory"][key])
        result["memory"]["compress_peak_vram_mb"] = None
        result["missing"]["memory.compress_peak_vram_mb"] = (
            "not measured separately by tnllm heal"
        )
        result["started_at"] = started.strftime("%Y-%m-%dT%H:%M:%SZ")
        result["duration_s"] = round(time.perf_counter() - start, 3)

    destination = Path("results") / cfg.name / result_path.name
    destination.parent.mkdir(exist_ok=True)
    pending = stage / destination.name
    with pending.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    os.replace(pending, destination)
    print(f"Resultado completo: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = load_config(args.config)
    variants = [variant for variant in cfg.variants if args.variant in (None, variant.label)]
    if not variants:
        parser.error("variante não encontrada")
    if cfg.evaluation.harness.limit is not None:
        parser.error("T012 exige a avaliação completa do harness")

    scratch = Path(".scratch")
    scratch.mkdir(exist_ok=True)
    try:
        with TemporaryDirectory(dir=scratch, prefix="t012-") as path:
            for variant in variants:
                run_variant(args.config, cfg, variant, Path(path), args.device)
    except subprocess.CalledProcessError as error:
        return error.returncode
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
