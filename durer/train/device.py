"""Device and dtype selection (CUDA, Apple Silicon MPS, CPU) with lazy torch imports."""

from __future__ import annotations

import importlib.metadata
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def runtime_versions() -> dict[str, str | None]:
    """Return installed runtime versions (Python, torch, transformers, peft, datasets)."""
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "peft", "datasets", "safetensors"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def pick_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    """Select accelerator device and safe compute dtype (no fp16 due to Qwen overflow)."""
    import torch

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        return torch.device("cuda"), dtype
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def sync_and_free(device: Any) -> None:
    """Synchronize accelerator stream and release cached allocator blocks."""
    import torch

    dev_type = getattr(device, "type", str(device))
    if dev_type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif dev_type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
