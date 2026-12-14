"""Small portability layer for CUDA, CPU, and PyTorch/XLA (TPU) runs.

PyTorch/XLA executes lazily: training code must call ``xm.mark_step()`` once
per optimiser step, and checkpoint state must be copied to CPU before
``torch.save``.  Keeping those details here avoids sprinkling TPU conditionals
through the model and trainer.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch


def is_xla(device: Any) -> bool:
    """Return True for an ``xla`` device (string or :class:`torch.device`)."""
    try:
        dev = torch.device(device) if isinstance(device, str) else device
        return str(dev.type) == "xla"
    except Exception:
        return False


def mark_step(device: Any) -> None:
    """Flush the lazy XLA graph.  No-op on CUDA/CPU."""
    if not is_xla(device):
        return
    import torch_xla.core.xla_model as xm

    xm.mark_step()


def empty_cache(device: Any) -> None:
    """Release the CUDA caching allocator; XLA/TPU have no equivalent call."""
    if is_xla(device):
        return
    try:
        dev = torch.device(device) if isinstance(device, str) else device
    except Exception:
        return
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def memory_info(device: Any) -> dict:
    """Best-effort device memory statistics in bytes.

    Returns ``{"total": int, "allocated": int}``.  On CPU, or when an XLA
    runtime does not expose memory info, both values are zero and the caller
    falls back to its configured budget.
    """
    if is_xla(device):
        try:
            import torch_xla.core.xla_model as xm

            info = xm.get_memory_info(torch.device(device))
            used = int(info.get("bytes_used", 0) or 0)
            limit = int(info.get("bytes_limit", 0) or 0)
            if limit <= 0:
                limit = int(info.get("peak_bytes_used", 0) or 0)
            return {"total": limit, "allocated": used}
        except Exception:
            return {"total": 0, "allocated": 0}
    try:
        dev = torch.device(device) if isinstance(device, str) else device
    except Exception:
        dev = torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        return {
            "total": int(torch.cuda.get_device_properties(dev).total_memory),
            "allocated": int(torch.cuda.memory_allocated(dev)),
        }
    return {"total": 0, "allocated": 0}


def autocast_context(device: Any, dtype: torch.dtype, enabled: bool):
    """Autocast for XLA, TPU, or CUDA, or a null context when disabled."""
    if not enabled:
        return contextlib.nullcontext()
    if is_xla(device):
        return torch.autocast("xla", dtype=dtype)
    try:
        dev_type = torch.device(device).type
    except Exception:
        dev_type = "cpu"
    if dev_type == "tpu":
        return torch.autocast("tpu", dtype=dtype)
    if torch.cuda.is_available() and dev_type == "cuda":
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def to_cpu_tree(value: Any) -> Any:
    """Recursively detach tensors (including XLA tensors) onto CPU."""
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: to_cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu_tree(v) for v in value)
    return value


def to_device_tree(value: Any, device: Any) -> Any:
    """Recursively move tensors in an optimiser/state dict to ``device``."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device_tree(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device_tree(v, device) for v in value)
    return value


__all__ = [
    "is_xla",
    "mark_step",
    "empty_cache",
    "memory_info",
    "autocast_context",
    "to_cpu_tree",
    "to_device_tree",
]