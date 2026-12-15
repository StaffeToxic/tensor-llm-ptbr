"""Generate docs/resultados.md and update the README results block from versioned results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from tnllm.report.figures import (
    MIB,
    FigureSpec,
    ReportError,
    load_results,
    render_size_quality_svg,
)
from tnllm.results import README_RESULTS_END, README_RESULTS_START


@dataclass(frozen=True)
class ReportSummary:
    """Summary of report generation or check."""

    experiments: tuple[str, ...]
    figures: tuple[Path, ...]
    resultados_path: Path
    readme_path: Path
    outdated: tuple[Path, ...] = ()

    @property
    def is_up_to_date(self) -> bool:
        return len(self.outdated) == 0


def _fmt_number(value: Any, decimals: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):.{decimals}f}{suffix}"


def _fmt_int(value: Any) -> str:
    if value is None:
        return "—"
    return f"{int(round(float(value)))}"


def _fmt_speed(stat: Mapping[str, Any] | None) -> str:
    if not isinstance(stat, Mapping) or stat.get("median") is None:
        return "—"
    med = float(stat["median"])
    std = stat.get("std")
    if std is None:
        return f"{med:.1f}"
    return f"{med:.1f} ± {float(std):.1f}"


def _fmt_kind(result: Mapping[str, Any]) -> str:
    kind = str(result["variant"]["kind"])
    if result.get("heal") is not None:
        return f"{kind} + healing"
    return kind


def _fmt_harness_f1(result: Mapping[str, Any]) -> str:
    quality = result.get("quality") or {}
    harness = quality.get("harness")
    if not isinstance(harness, Mapping):
        return "—"
    faquad = harness.get("faquad_nli")
    if not isinstance(faquad, Mapping):
        return "—"
    if faquad.get("f1_macro") is not None:
        return f"{float(faquad['f1_macro']):.3f}"
    if faquad.get("accuracy") is not None:
        return f"{float(faquad['accuracy']):.3f}"
    return "—"


def _render_variant_table(results: Sequence[Mapping[str, Any]]) -> str:
    header = (
        "| Variante | Tipo | Pesos (MiB) | Razão vs. denso | Perplexidade ↓ | "
        "FaQuAD-NLI F1 ↑ | Decode (tok/s) ↑ | Pico VRAM (MB) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|"
    )
    rows: list[str] = [header]
    for res in results:
        size = res.get("size") or {}
        weight_bytes = size.get("weight_bytes")
        weight_mib = (float(weight_bytes) / MIB) if weight_bytes is not None else None
        ratio = size.get("compression_ratio_vs_dense")

        quality = res.get("quality") or {}
        ppl = quality.get("perplexity") or {}
        ppl_val = ppl.get("value")

        speed = res.get("speed") or {}
        decode_str = _fmt_speed(speed.get("decode_tok_s"))

        memory = res.get("memory") or {}
        peak_vram = memory.get("peak_vram_mb")

        rows.append(
            f"| `{res['variant']['label']}` "
            f"| {_fmt_kind(res)} "
            f"| {_fmt_number(weight_mib, 1)} "
            f"| {_fmt_number(ratio, 2, '×')} "
            f"| {_fmt_number(ppl_val, 2)} "
            f"| {_fmt_harness_f1(res)} "
            f"| {decode_str} "
            f"| {_fmt_int(peak_vram)} |"
        )
    return "\n".join(rows)


def _render_environment_line(results: Sequence[Mapping[str, Any]]) -> str:
    env = results[0]["environment"]
    gpu = env.get("gpu") or "CPU"
    cuda = env.get("cuda") or "n/a"
    torch_v = env.get("torch") or "n/a"
    commit = env.get("git_commit") or "n/a"
    short_commit = commit[:10] if isinstance(commit, str) else "n/a"
    return (
        f"Ambiente: GPU `{gpu}`, CUDA `{cuda}`, PyTorch `{torch_v}`, "
        f"commit `{short_commit}` (`git_dirty: false`)."
    )


def render_resultados_markdown(
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    figures: Mapping[str, FigureSpec],
    *,
    figure_rel_prefix: str = "figures",
) -> str:
    """Render the full docs/resultados.md document from validated results."""
    lines: list[str] = [
        "# Resultados",
        "",
        "Este arquivo é gerado automaticamente por `tnllm report` a partir dos JSONs "
        "versionados em `results/`. Não edite à mão.",
        "",
    ]

    for exp, items in grouped.items():
        fig = figures[exp]
        model = items[0]["model"]
        seed = items[0]["seed"]
        fig_path = f"{figure_rel_prefix.rstrip('/')}/{fig.filename}"

        lines.extend(
            [
                f"## {exp}",
                "",
                f"- **Modelo**: `{model['id']}` (revisão `{model['revision']}`, "
                f"licença `{model['license']}`, dtype `{model['dtype']}`, semente `{seed}`)",
                f"- **{_render_environment_line(items)}**",
                "",
                f"![{fig.alt_text}]({fig_path})",
                "",
                f"*{fig.caption}*",
                "",
                _render_variant_table(items),
                "",
            ]
        )

        healed = [r for r in items if r.get("heal") is not None]
        if healed:
            lines.extend(
                [
                    "### Re-treino curto (healing)",
                    "",
                    "| Variante | Tokens | Minutos | Pico VRAM (MB) | Perplexidade antes → depois | Revisão do dataset |",
                    "|---|---:|---:|---:|---|---|",
                ]
            )
            for res in healed:
                h = res["heal"]
                lines.append(
                    f"| `{res['variant']['label']}` "
                    f"| {_fmt_int(h.get('tokens'))} "
                    f"| {_fmt_number(h.get('minutes'), 1)} "
                    f"| {_fmt_int(h.get('peak_vram_mb'))} "
                    f"| {_fmt_number(h.get('perplexity_before'), 2)} → {_fmt_number(h.get('perplexity_after'), 2)} "
                    f"| `{h.get('dataset_revision') or '—'}` |"
                )
            lines.append("")

        missing_notes: list[str] = []
        for res in items:
            missing = res.get("missing") or {}
            for field_path, reason in sorted(missing.items()):
                missing_notes.append(f"`{res['variant']['label']}` / `{field_path}`: {reason}")
        if missing_notes:
            lines.append("### Campos não medidos (`missing`)")
            lines.append("")
            for note in missing_notes:
                lines.append(f"- {note}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_readme_results_block(
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    figures: Mapping[str, FigureSpec],
    *,
    figure_rel_prefix: str = "docs/figures",
    resultados_rel_path: str = "docs/resultados.md",
) -> str:
    """Render the Markdown content placed between <!-- results:start --> and <!-- results:end -->."""
    lines: list[str] = []
    for exp, items in grouped.items():
        fig = figures[exp]
        fig_path = f"{figure_rel_prefix.rstrip('/')}/{fig.filename}"
        lines.extend(
            [
                f"### {exp}",
                "",
                f"![{fig.alt_text}]({fig_path})",
                "",
                f"*{fig.caption}*",
                "",
                _render_variant_table(items),
                "",
                _render_environment_line(items),
                "",
            ]
        )
    lines.append(
        f"Detalhes completos por experimento e ambiente em [{resultados_rel_path}]({resultados_rel_path})."
    )
    return "\n".join(lines).rstrip()


def update_readme_text(readme_text: str, results_block: str) -> str:
    """Replace only the content between README_RESULTS_START and README_RESULTS_END."""
    normalized = readme_text.replace("\r\n", "\n")
    start_count = normalized.count(README_RESULTS_START)
    end_count = normalized.count(README_RESULTS_END)
    if start_count != 1 or end_count != 1:
        raise ReportError(
            f"README deve conter exatamente um marcador {README_RESULTS_START} e um {README_RESULTS_END}."
        )
    start_idx = normalized.index(README_RESULTS_START)
    end_idx = normalized.index(README_RESULTS_END)
    if end_idx < start_idx:
        raise ReportError(
            f"Marcador {README_RESULTS_END} aparece antes de {README_RESULTS_START} no README."
        )

    before = normalized[: start_idx + len(README_RESULTS_START)]
    after = normalized[end_idx:]
    updated = f"{before}\n{results_block.strip()}\n{after}"
    if not updated.endswith("\n"):
        updated += "\n"
    return updated


def _relative_posix(target: Path, base_dir: Path) -> str:
    try:
        return target.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def generate_report(
    results_dir: str | Path = Path("results"),
    figures_dir: str | Path = Path("docs/figures"),
    resultados_path: str | Path = Path("docs/resultados.md"),
    readme_path: str | Path = Path("README.md"),
    *,
    check: bool = False,
) -> ReportSummary:
    """Generate (or check) SVG figures, docs/resultados.md, and README results block."""
    grouped = load_results(results_dir)
    figures_map: dict[str, FigureSpec] = {
        exp: render_size_quality_svg(exp, items) for exp, items in grouped.items()
    }

    fig_dir = Path(figures_dir)
    res_md_path = Path(resultados_path)
    rdm_path = Path(readme_path)

    if not rdm_path.exists():
        raise ReportError(f"Arquivo README não encontrado: {rdm_path}")

    fig_prefix_for_resultados = _relative_posix(fig_dir, res_md_path.parent)
    fig_prefix_for_readme = _relative_posix(fig_dir, rdm_path.parent)
    resultados_rel_for_readme = _relative_posix(res_md_path, rdm_path.parent)

    resultados_text = render_resultados_markdown(
        grouped,
        figures_map,
        figure_rel_prefix=fig_prefix_for_resultados,
    )
    readme_block = render_readme_results_block(
        grouped,
        figures_map,
        figure_rel_prefix=fig_prefix_for_readme,
        resultados_rel_path=resultados_rel_for_readme,
    )
    current_readme = rdm_path.read_text(encoding="utf-8")
    updated_readme = update_readme_text(current_readme, readme_block)

    expected_files: list[tuple[Path, str]] = []
    figure_paths: list[Path] = []
    for exp in grouped:
        spec = figures_map[exp]
        f_path = fig_dir / spec.filename
        figure_paths.append(f_path)
        expected_files.append((f_path, spec.svg_content))
    expected_files.append((res_md_path, resultados_text))
    expected_files.append((rdm_path, updated_readme))

    if check:
        outdated: list[Path] = []
        for path, expected_content in expected_files:
            if not path.exists():
                outdated.append(path)
                continue
            actual = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            if actual != expected_content:
                outdated.append(path)
        return ReportSummary(
            experiments=tuple(grouped.keys()),
            figures=tuple(figure_paths),
            resultados_path=res_md_path,
            readme_path=rdm_path,
            outdated=tuple(outdated),
        )

    fig_dir.mkdir(parents=True, exist_ok=True)
    res_md_path.parent.mkdir(parents=True, exist_ok=True)
    for path, content in expected_files:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)

    return ReportSummary(
        experiments=tuple(grouped.keys()),
        figures=tuple(figure_paths),
        resultados_path=res_md_path,
        readme_path=rdm_path,
        outdated=(),
    )
