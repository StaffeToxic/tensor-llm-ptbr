"""Load validated results and generate deterministic SVG size x quality figures."""

from __future__ import annotations

import io
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
from matplotlib.backends.backend_svg import FigureCanvasSVG
from matplotlib.figure import Figure

from tnllm.results import read_result

MIB = 1024 * 1024

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")

_KIND_STYLES: dict[str, tuple[str, str, str]] = {
    "dense": ("#1f2937", "D", "Denso 16 bits"),
    "mpo": ("#2563eb", "o", "MPO (sem healing)"),
    "mpo_healed": ("#0891b2", "P", "MPO + healing"),
    "bnb_int8": ("#d97706", "s", "Quantização int8"),
    "bnb_nf4": ("#dc2626", "^", "Quantização NF4"),
    "svd_flat": ("#7c3aed", "v", "SVD plana"),
}
_DEFAULT_STYLE = ("#4b5563", "X", "Outra variante")


class ReportError(ValueError):
    """Raised when report generation cannot proceed."""


class DirtyResultError(ReportError):
    """Raised when a result file was recorded on a dirty working tree (git_dirty: true)."""


@dataclass(frozen=True)
class FigureSpec:
    """Generated SVG figure along with its accessible alt text and caption."""

    experiment: str
    filename: str
    svg_content: str
    alt_text: str
    caption: str


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip()).strip("-")
    return slug or "experiment"


def _effective_kind(result: Mapping[str, Any]) -> str:
    kind = str(result["variant"]["kind"])
    if kind == "mpo" and result.get("heal") is not None:
        return "mpo_healed"
    return kind


def _style_for_result(result: Mapping[str, Any]) -> tuple[str, str, str]:
    eff_kind = _effective_kind(result)
    if eff_kind in _KIND_STYLES:
        return _KIND_STYLES[eff_kind]
    return (_DEFAULT_STYLE[0], _DEFAULT_STYLE[1], eff_kind)


def sort_results(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return results in a stable, deterministic order (dense first, then by size desc, label)."""

    def _sort_key(item: Mapping[str, Any]) -> tuple[int, float, str]:
        kind = str(item["variant"]["kind"])
        size = item.get("size") or {}
        weight_bytes = size.get("weight_bytes")
        # Negative weight_bytes so larger models appear first (dense -> compressed progression)
        size_key = -float(weight_bytes) if weight_bytes is not None else float("inf")
        return (0 if kind == "dense" else 1, size_key, str(item["variant"]["label"]))

    return [dict(r) for r in sorted(results, key=_sort_key)]


def load_results(results_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Read and validate all result JSON files under results_dir using tnllm.results.read_result.

    Refuses any result whose ``environment.git_dirty`` is True (Principle III).
    Returns a mapping ``experiment -> sorted list of result dicts``.
    """
    base = Path(results_dir)
    if not base.exists() or not base.is_dir():
        raise ReportError(f"Diretório de resultados não encontrado: {base}")

    json_files = sorted(
        base.rglob("*.json"),
        key=lambda p: p.relative_to(base).as_posix(),
    )
    if not json_files:
        raise ReportError(f"Nenhum arquivo de resultado (*.json) encontrado em: {base}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in json_files:
        data = read_result(path)
        if data["environment"]["git_dirty"] is True:
            raise DirtyResultError(
                f"Resultado recusado por git_dirty=true: {path} "
                f"(experimento={data['experiment']!r}, variante={data['variant']['label']!r}). "
                "Resultados em árvore suja não podem ser publicados (Princípio III)."
            )
        grouped[str(data["experiment"])].append(data)

    return {exp: sort_results(grouped[exp]) for exp in sorted(grouped.keys())}


def _extract_harness_metric(result: Mapping[str, Any]) -> tuple[str, float] | None:
    quality = result.get("quality") or {}
    harness = quality.get("harness")
    if not isinstance(harness, Mapping):
        return None
    faquad = harness.get("faquad_nli")
    if isinstance(faquad, Mapping):
        if faquad.get("f1_macro") is not None:
            return ("FaQuAD-NLI F1-macro (maior é melhor)", float(faquad["f1_macro"]))
        if faquad.get("accuracy") is not None:
            return ("FaQuAD-NLI acurácia (maior é melhor)", float(faquad["accuracy"]))
    return None


def _label_points(ax: Any, points: list[tuple[Mapping[str, Any], float, float]]) -> None:
    """Label points on their right, moving labels up when neighbours would overlap."""
    ax.autoscale_view()
    to_points = 72.0 / ax.figure.dpi
    placed: list[tuple[float, float]] = []
    for res, x_mib, y_val in sorted(points, key=lambda point: (point[2], point[1])):
        x_pt, y_pt = (float(v) * to_points for v in ax.transData.transform((x_mib, y_val)))
        label_y = y_pt - 3.0
        for other_x, other_y in placed:  # already sorted from bottom to top
            if abs(other_x - x_pt) < 90.0 and label_y < other_y + 10.0:
                label_y = other_y + 10.0
        placed.append((x_pt, label_y))
        ax.annotate(
            str(res["variant"]["label"]),
            (x_mib, y_val),
            textcoords="offset points",
            xytext=(8, label_y - y_pt),
            fontsize=8,
            color="#0f172a",
            zorder=5,
        )


def render_size_quality_svg(
    experiment: str,
    results: Sequence[Mapping[str, Any]],
) -> FigureSpec:
    """Render a deterministic SVG chart of weight size (MiB) vs quality for all variants."""
    ordered = sort_results(results)
    if not ordered:
        raise ReportError(f"Experimento sem variantes: {experiment}")

    model_ids = sorted({str(r["model"]["id"]) for r in ordered})
    model_desc = ", ".join(model_ids)

    ppl_points: list[tuple[Mapping[str, Any], float, float]] = []
    harness_points: list[tuple[Mapping[str, Any], float, float]] = []
    harness_ylabel = "FaQuAD-NLI F1-macro (maior é melhor)"

    for res in ordered:
        size = res.get("size") or {}
        weight_bytes = size.get("weight_bytes")
        if weight_bytes is None:
            continue
        size_mib = float(weight_bytes) / MIB

        quality = res.get("quality") or {}
        ppl = quality.get("perplexity") or {}
        if ppl.get("value") is not None:
            ppl_points.append((res, size_mib, float(ppl["value"])))

        h_metric = _extract_harness_metric(res)
        if h_metric is not None:
            harness_ylabel, h_val = h_metric
            harness_points.append((res, size_mib, h_val))

    if not ppl_points and not harness_points:
        raise ReportError(
            f"Experimento {experiment!r} não possui pares (weight_bytes, qualidade) medidos para plotar."
        )

    has_two_panels = bool(ppl_points) and bool(harness_points)
    rc_overrides = {
        "svg.hashsalt": "tnllm-report",
        "svg.fonttype": "none",
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
    }

    with matplotlib.rc_context(rc_overrides):
        if has_two_panels:
            fig = Figure(figsize=(11.0, 4.6), dpi=100)
            axes = [fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)]
        else:
            fig = Figure(figsize=(6.8, 4.6), dpi=100)
            axes = [fig.add_subplot(1, 1, 1)]

        FigureCanvasSVG(fig)
        fig.patch.set_facecolor("#ffffff")

        def _plot_panel(
            ax: Any,
            points: list[tuple[Mapping[str, Any], float, float]],
            ylabel: str,
            panel_title: str,
        ) -> None:
            ax.set_facecolor("#f8fafc")
            ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.8)
            ax.set_axisbelow(True)

            seen_legends: set[str] = set()
            for res, x_mib, y_val in points:
                color, marker, legend_label = _style_for_result(res)
                label_arg = legend_label if legend_label not in seen_legends else "_nolegend_"
                seen_legends.add(legend_label)

                ax.scatter(
                    [x_mib],
                    [y_val],
                    c=color,
                    marker=marker,
                    s=72,
                    edgecolors="#ffffff",
                    linewidths=0.8,
                    zorder=4,
                    label=label_arg,
                )

            ax.set_xlabel("Memória de pesos (MiB)", fontsize=9.5, color="#0f172a")
            ax.set_ylabel(ylabel, fontsize=9.5, color="#0f172a")
            ax.set_title(panel_title, fontsize=10.5, fontweight="bold", color="#0f172a")
            ax.margins(x=0.18, y=0.18)
            _label_points(ax, points)
            ax.legend(
                loc="best",
                fontsize=8,
                frameon=True,
                facecolor="#ffffff",
                edgecolor="#cbd5e1",
            )

        if has_two_panels:
            _plot_panel(axes[0], ppl_points, "Perplexidade (menor é melhor)", "Tamanho × Perplexidade")
            _plot_panel(axes[1], harness_points, harness_ylabel, "Tamanho × FaQuAD-NLI")
            fig.suptitle(
                f"{experiment} — {model_desc}",
                fontsize=11.5,
                fontweight="bold",
                color="#0f172a",
            )
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        elif ppl_points:
            _plot_panel(
                axes[0],
                ppl_points,
                "Perplexidade (menor é melhor)",
                f"{experiment} ({model_desc}) — Tamanho × Qualidade",
            )
            fig.tight_layout()
        else:
            _plot_panel(
                axes[0],
                harness_points,
                harness_ylabel,
                f"{experiment} ({model_desc}) — Tamanho × Qualidade",
            )
            fig.tight_layout()

        buf = io.StringIO()
        fig.savefig(
            buf,
            format="svg",
            metadata={"Date": None, "Creator": "tnllm"},
        )
        svg_text = buf.getvalue().replace("\r\n", "\n")
        if not svg_text.endswith("\n"):
            svg_text += "\n"

    filename = f"{_slugify(experiment)}-size-quality.svg"
    n_variants = len(ordered)
    alt_text = (
        f"Gráfico de dispersão tamanho versus qualidade para o experimento {experiment} "
        f"({model_desc}), comparando {n_variants} variantes em memória de pesos (MiB) e "
        "qualidade medida."
    )
    caption = (
        f"Tamanho × qualidade em {experiment} ({model_desc}). "
        f"Observe o compromisso entre memória de pesos (MiB) e qualidade nas {n_variants} "
        "variantes avaliadas, incluindo MPO e baselines no mesmo gráfico."
    )
    return FigureSpec(
        experiment=experiment,
        filename=filename,
        svg_content=svg_text,
        alt_text=alt_text,
        caption=caption,
    )


def generate_figures(
    results_dir: str | Path,
    figures_dir: str | Path | None = None,
) -> list[FigureSpec]:
    """Generate all experiment SVG figures; write to figures_dir if provided."""
    grouped = load_results(results_dir)
    specs = [render_size_quality_svg(exp, items) for exp, items in grouped.items()]

    if figures_dir is not None:
        out_dir = Path(figures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            out_path = out_dir / spec.filename
            with out_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(spec.svg_content)

    return specs
