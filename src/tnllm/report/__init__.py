"""Report generation: SVG figures, docs/resultados.md table, and README block."""

from tnllm.report.figures import (
    DirtyResultError,
    FigureSpec,
    ReportError,
    generate_figures,
    load_results,
    render_size_quality_svg,
)
from tnllm.report.readme import (
    ReportSummary,
    generate_report,
    render_readme_results_block,
    render_resultados_markdown,
    update_readme_text,
)

__all__ = [
    "DirtyResultError",
    "FigureSpec",
    "ReportError",
    "ReportSummary",
    "generate_figures",
    "generate_report",
    "load_results",
    "render_readme_results_block",
    "render_resultados_markdown",
    "render_size_quality_svg",
    "update_readme_text",
]
