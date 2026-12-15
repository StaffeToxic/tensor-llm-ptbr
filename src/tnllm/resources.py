"""Read available system and CUDA memory in bytes."""

import psutil
import torch


def free_ram_bytes() -> int:
    return psutil.virtual_memory().available


def free_vram_bytes() -> int | None:
    """Return free memory on the current CUDA device, if available."""
    if not torch.cuda.is_available():
        return None
    free_bytes, _ = torch.cuda.mem_get_info()
    return free_bytes
