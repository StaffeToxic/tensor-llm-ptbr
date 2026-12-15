"""Command-line entry point."""

import argparse
import sys

from tnllm.resources import free_ram_bytes, free_vram_bytes


class PortugueseParser(argparse.ArgumentParser):
    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "uso:", 1)

    def error(self, message: str) -> None:
        self.print_usage()
        self.exit(2, f"{self.prog}: comando ou argumentos inválidos. Use --help.\n")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = PortugueseParser(
        prog="tnllm",
        description="Consulte a memória disponível para compressão.",
        usage="tnllm resources",
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("command", nargs="?", choices=["resources"])
    args = parser.parse_args(argv)
    if args.help:
        print("Uso: tnllm resources\nMostra a RAM e a VRAM disponíveis.")
        return 0
    if args.command is None:
        parser.error("missing command")

    ram_bytes = free_ram_bytes()
    vram_bytes = free_vram_bytes()
    print(f"RAM disponível: {ram_bytes / 1024**2:.0f} MiB")
    if vram_bytes is None:
        print("VRAM disponível: indisponível (CUDA não detectada)")
    else:
        print(f"VRAM disponível: {vram_bytes / 1024**2:.0f} MiB")
    return 0
