import os
import re
import subprocess
import sys
from pathlib import Path


def test_resources_reports_available_memory_in_utf8():
    executable = Path(sys.executable).with_name(
        "tnllm.exe" if sys.platform == "win32" else "tnllm"
    )
    result = subprocess.run(
        [str(executable), "resources"],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252"},
        check=True,
    )

    ram, vram = result.stdout.decode("utf-8").splitlines()
    assert re.fullmatch(r"RAM disponível: [0-9]+ MiB", ram)
    assert re.fullmatch(r"VRAM disponível: [0-9]+ MiB", vram) or (
        vram == "VRAM disponível: indisponível (CUDA não detectada)"
    )
