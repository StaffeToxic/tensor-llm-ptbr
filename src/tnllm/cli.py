"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


class PortugueseParser(argparse.ArgumentParser):
    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "uso:", 1)

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: comando ou argumentos inválidos. Use --help.\n")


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
                "  report     Gera docs/figures/*.svg, docs/resultados.md e o bloco do README (--check valida)."
            )
            return 0
        parser.error("missing command")

    if args.command == "resources":
        if args.help:
            print("Uso: tnllm resources\nMostra a RAM e a VRAM disponíveis.")
            return 0
        return _cmd_resources()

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
