"""Contract tests for report generation (SVG figures, docs/resultados.md, README block, CLI)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tnllm.report import DirtyResultError, ReportError, generate_report, load_results
from tnllm.results import (
    README_RESULTS_END,
    README_RESULTS_START,
    ResultValidationError,
    read_result,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_RESULTS = REPO_ROOT / "tests" / "fixtures" / "results"
REPO_README = REPO_ROOT / "README.md"

EXPECTED_VARIANTS = {
    "dense-bf16",
    "mpo-chi64",
    "mpo-chi32",
    "mpo-chi32-healed",
    "bnb-int8",
    "bnb-nf4",
    "svd-flat-180mb",
}


def _tnllm_executable() -> Path:
    return Path(sys.executable).with_name("tnllm.exe" if sys.platform == "win32" else "tnllm")


def _prepare_workspace(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    results_dir = tmp_path / "results"
    shutil.copytree(FIXTURES_RESULTS, results_dir)
    figures_dir = tmp_path / "docs" / "figures"
    resultados_md = tmp_path / "docs" / "resultados.md"
    readme_md = tmp_path / "README.md"
    shutil.copyfile(REPO_README, readme_md)
    return results_dir, figures_dir, resultados_md, readme_md


def _extract_results_block(readme_text: str) -> str:
    start = readme_text.index(README_RESULTS_START) + len(README_RESULTS_START)
    end = readme_text.index(README_RESULTS_END)
    return readme_text[start:end]


def test_fixtures_are_valid_schema_v1():
    json_files = sorted(FIXTURES_RESULTS.rglob("*.json"))
    assert len(json_files) == len(EXPECTED_VARIANTS)
    labels = set()
    for path in json_files:
        data = read_result(path)
        assert data["environment"]["git_dirty"] is False
        labels.add(data["variant"]["label"])
    assert labels == EXPECTED_VARIANTS


def test_generate_report_creates_svg_table_and_readme_block(tmp_path: Path):
    results_dir, figures_dir, resultados_md, readme_md = _prepare_workspace(tmp_path)
    original_readme = readme_md.read_text(encoding="utf-8").replace("\r\n", "\n")

    summary = generate_report(
        results_dir=results_dir,
        figures_dir=figures_dir,
        resultados_path=resultados_md,
        readme_path=readme_md,
        check=False,
    )

    assert summary.experiments == ("tucano160m-fixture",)
    assert len(summary.figures) == 1
    svg_path = summary.figures[0]
    assert svg_path.exists()
    assert svg_path.suffix == ".svg"

    # SVG must be valid UTF-8 LF XML containing every variant label (including worse-than-baseline)
    raw_svg_bytes = svg_path.read_bytes()
    assert b"\r\n" not in raw_svg_bytes
    svg_text = raw_svg_bytes.decode("utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    for label in EXPECTED_VARIANTS:
        assert label in svg_text, f"Variant {label!r} missing from generated SVG"
    assert "Memória de pesos (MiB)" in svg_text
    assert "Perplexidade" in svg_text

    # docs/resultados.md must exist, be UTF-8 LF, list all variants, healing, alt text & caption
    raw_res_bytes = resultados_md.read_bytes()
    assert b"\r\n" not in raw_res_bytes
    res_text = raw_res_bytes.decode("utf-8")
    for label in EXPECTED_VARIANTS:
        assert f"`{label}`" in res_text
    assert "Re-treino curto (healing)" in res_text
    assert re.search(
        r"!\[[^\]]{10,}\]\(figures/tucano160m-fixture-size-quality\.svg\)\n\n\*[^*]{10,}\*",
        res_text,
    ), "docs/resultados.md figure must include non-empty alt text and caption"

    # README.md must change ONLY between markers and keep US5 sections intact
    updated_readme = readme_md.read_text(encoding="utf-8")
    assert "\r\n" not in updated_readme
    before_orig = original_readme.split(README_RESULTS_START, 1)[0]
    after_orig = original_readme.split(README_RESULTS_END, 1)[1]
    before_new = updated_readme.split(README_RESULTS_START, 1)[0]
    after_new = updated_readme.split(README_RESULTS_END, 1)[1]
    assert before_new == before_orig
    assert after_new == after_orig

    block = _extract_results_block(updated_readme)
    for label in EXPECTED_VARIANTS:
        assert f"`{label}`" in block
    assert re.search(
        r"!\[[^\]]{10,}\]\(docs/figures/tucano160m-fixture-size-quality\.svg\)\n\n\*[^*]{10,}\*",
        block,
    ), "README results block figure must include non-empty alt text and caption"

    # SC-008: updated README has >= 3 figures (2 Mermaid diagrams + >= 1 generated SVG)
    mermaid_count = len(re.findall(r"^```mermaid\n", updated_readme, re.MULTILINE))
    svg_img_count = len(re.findall(r"!\[[^\]]+\]\([^)]+\.svg\)", updated_readme))
    assert mermaid_count + svg_img_count >= 3

    # Check mode immediately passes (proves SVG and Markdown generation is deterministic)
    check_summary = generate_report(
        results_dir=results_dir,
        figures_dir=figures_dir,
        resultados_path=resultados_md,
        readme_path=readme_md,
        check=True,
    )
    assert check_summary.is_up_to_date


def test_sabotaged_fixture_mutation_changes_svg_and_readme_and_fails_check(tmp_path: Path):
    results_dir, figures_dir, resultados_md, readme_md = _prepare_workspace(tmp_path)

    first = generate_report(
        results_dir=results_dir,
        figures_dir=figures_dir,
        resultados_path=resultados_md,
        readme_path=readme_md,
    )
    svg_before = first.figures[0].read_text(encoding="utf-8")
    block_before = _extract_results_block(readme_md.read_text(encoding="utf-8"))
    resultados_before = resultados_md.read_text(encoding="utf-8")

    # Sabotage: alter a fixture result (perplexity and weight_bytes of mpo-chi32)
    target_json = results_dir / "tucano160m-fixture" / "mpo-chi32.json"
    payload = json.loads(target_json.read_text(encoding="utf-8"))
    payload["quality"]["perplexity"]["value"] = 35.9
    payload["size"]["weight_bytes"] = 150000000
    target_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Gate must fail --check because figure, table and README block are now stale
    stale = generate_report(
        results_dir=results_dir,
        figures_dir=figures_dir,
        resultados_path=resultados_md,
        readme_path=readme_md,
        check=True,
    )
    assert not stale.is_up_to_date
    assert first.figures[0] in stale.outdated
    assert resultados_md in stale.outdated
    assert readme_md in stale.outdated

    # Regenerating must change SVG, docs/resultados.md, and README block
    second = generate_report(
        results_dir=results_dir,
        figures_dir=figures_dir,
        resultados_path=resultados_md,
        readme_path=readme_md,
    )
    svg_after = second.figures[0].read_text(encoding="utf-8")
    block_after = _extract_results_block(readme_md.read_text(encoding="utf-8"))
    resultados_after = resultados_md.read_text(encoding="utf-8")

    assert svg_after != svg_before, "Altering a fixture result must change the SVG figure"
    assert block_after != block_before, "Altering a fixture result must change the README block"
    assert resultados_after != resultados_before
    assert "35.90" in block_after
    assert "35.90" in resultados_after


def test_git_dirty_result_is_refused(tmp_path: Path):
    results_dir, figures_dir, resultados_md, readme_md = _prepare_workspace(tmp_path)

    dirty_json = results_dir / "tucano160m-fixture" / "mpo-chi64.json"
    payload = json.loads(dirty_json.read_text(encoding="utf-8"))
    payload["environment"]["git_dirty"] = True
    dirty_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(DirtyResultError, match="git_dirty"):
        load_results(results_dir)

    with pytest.raises(DirtyResultError, match="git_dirty"):
        generate_report(
            results_dir=results_dir,
            figures_dir=figures_dir,
            resultados_path=resultados_md,
            readme_path=readme_md,
        )


def test_invalid_result_schema_is_refused_via_results_validator(tmp_path: Path):
    results_dir, figures_dir, resultados_md, readme_md = _prepare_workspace(tmp_path)

    broken_json = results_dir / "tucano160m-fixture" / "dense-bf16.json"
    payload = json.loads(broken_json.read_text(encoding="utf-8"))
    payload["quality"]["perplexity"]["value"] = None  # null without missing entry
    broken_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with pytest.raises(ResultValidationError, match="quality.perplexity.value"):
        generate_report(
            results_dir=results_dir,
            figures_dir=figures_dir,
            resultados_path=resultados_md,
            readme_path=readme_md,
        )


def test_missing_readme_markers_raises_report_error(tmp_path: Path):
    results_dir, figures_dir, resultados_md, readme_md = _prepare_workspace(tmp_path)
    readme_md.write_text("# Sem marcadores\n", encoding="utf-8", newline="\n")

    with pytest.raises(ReportError, match="marcador"):
        generate_report(
            results_dir=results_dir,
            figures_dir=figures_dir,
            resultados_path=resultados_md,
            readme_path=readme_md,
        )


def test_cli_report_and_check_and_dirty_rejection(tmp_path: Path):
    results_dir, figures_dir, resultados_md, readme_md = _prepare_workspace(tmp_path)
    exe = _tnllm_executable()
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    common_args = [
        "--results-dir",
        str(results_dir),
        "--figures-dir",
        str(figures_dir),
        "--resultados-out",
        str(resultados_md),
        "--readme",
        str(readme_md),
    ]

    # Before generation, --check must fail (exit 1)
    before_check = subprocess.run(
        [str(exe), "report", "--check", *common_args],
        capture_output=True,
        env=env,
        check=False,
    )
    assert before_check.returncode == 1
    assert "desatualizado" in before_check.stderr.decode("utf-8").lower()

    # Generate report (exit 0)
    gen = subprocess.run(
        [str(exe), "report", *common_args],
        capture_output=True,
        env=env,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr.decode("utf-8")
    assert "Relatório gerado" in gen.stdout.decode("utf-8")

    # After generation, --check must pass (exit 0)
    after_check = subprocess.run(
        [str(exe), "report", "--check", *common_args],
        capture_output=True,
        env=env,
        check=False,
    )
    assert after_check.returncode == 0, after_check.stderr.decode("utf-8")
    assert "Relatório atualizado" in after_check.stdout.decode("utf-8")

    # Sabotage git_dirty: true -> CLI must refuse (exit 1)
    dirty_json = results_dir / "tucano160m-fixture" / "bnb-nf4.json"
    payload = json.loads(dirty_json.read_text(encoding="utf-8"))
    payload["environment"]["git_dirty"] = True
    dirty_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    dirty_run = subprocess.run(
        [str(exe), "report", *common_args],
        capture_output=True,
        env=env,
        check=False,
    )
    assert dirty_run.returncode == 1
    assert "git_dirty" in dirty_run.stderr.decode("utf-8")
