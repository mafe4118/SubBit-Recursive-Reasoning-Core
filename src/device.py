"""Device selection utilities supporting DirectML, CUDA/ROCm, and CPU."""

from __future__ import annotations

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Select the best available compute device.

    Args:
        prefer: One of "auto", "directml", "cuda", or "cpu".
    """
    prefer = prefer.lower()
    if prefer == "cpu":
        return torch.device("cpu")

    if prefer in ("auto", "directml"):
        try:
            import torch_directml

            if torch_directml.is_available():
                return torch_directml.device()
        except Exception:
            if prefer == "directml":
                raise

    if prefer in ("auto", "cuda"):
        try:
            if torch.cuda.is_available():
                return torch.device("cuda")
        except Exception:
            if prefer == "cuda":
                raise

    return torch.device("cpu")


def device_name(dev: torch.device) -> str:
    """Return a human-readable name for a torch device."""
    dev_str = str(dev)
    if "privateuseone" in dev_str:
        try:
            import torch_directml

            idx = dev.index if dev.index is not None else 0
            return f"DirectML ({torch_directml.device_name(idx)})"
        except Exception:
            return f"DirectML ({dev_str})"
    if dev.type == "cuda":
        try:
            return f"CUDA/ROCm ({torch.cuda.get_device_name(dev)})"
        except Exception:
            return f"CUDA/ROCm ({dev_str})"
    return "CPU"
