"""Read available system and CUDA memory in bytes."""

import psutil
import torch


MIB = 1024**2


class InsufficientMemoryError(RuntimeError):
    """Compression could not fit within the available memory."""

    exit_code = 3


def free_ram_bytes() -> int:
    return psutil.virtual_memory().available


def free_vram_bytes(device: torch.device | None = None) -> int | None:
    """Return free memory on the requested or current CUDA device."""
    if not torch.cuda.is_available():
        return None
    free_bytes, _ = torch.cuda.mem_get_info(device)
    return free_bytes


def require_memory(
    *, ram_bytes: int = 0, vram_bytes: int = 0, device: torch.device | None = None
) -> None:
    """Check memory floors without allocating model weights."""
    if ram_bytes:
        available = free_ram_bytes()
        if available < ram_bytes:
            raise InsufficientMemoryError(
                f"RAM insuficiente: {available / MIB:.1f} MiB livres, "
                f"{ram_bytes / MIB:.1f} MiB necessários."
            )
    if vram_bytes:
        available = free_vram_bytes(device)
        if available is None:
            raise InsufficientMemoryError("VRAM insuficiente: CUDA indisponível.")
        if available < vram_bytes:
            raise InsufficientMemoryError(
                f"VRAM insuficiente: {available / MIB:.1f} MiB livres, "
                f"{vram_bytes / MIB:.1f} MiB necessários."
            )
