"""Optional TorchTPU (``device='tpu'``) support.

PyTorch/XLA registers the ``xla`` device and is deprecated in favour of
TorchTPU (``torch.device("tpu")``).  Both are lazy graph backends that need an
explicit ``mark_step`` per optimizer step and CPU-side state for ``torch.save``.
"""

import importlib

import torch

from accelerator import is_xla


def is_tpu(device) -> bool:
    """Return True for a TorchTPU ``tpu`` device."""
    try:
        dev = torch.device(device) if isinstance(device, str) else device
        return str(dev.type) == "tpu"
    except Exception:
        return False


def is_lazy(device) -> bool:
    """True for TPU-family devices driven by an XLA compiler (xla or tpu)."""
    return is_xla(device) or is_tpu(device)


def mark_step(device) -> None:
    """Flush the pending graph.  No-op for CUDA/CPU."""
    if is_xla(device):
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    elif is_tpu(device):
        step = getattr(torch, "_tpu_mark_step", None) or getattr(torch, "tpu_mark_step", None)
        if step is not None:
            step()


def import_backend(device) -> str:
    """Import the backend that registers ``device`` and return its name."""
    if is_xla(device):
        importlib.import_module("torch_xla")
        return "torch_xla"
    if is_tpu(device):
        importlib.import_module("torch_tpu")
        return "torch_tpu"
    return "native"


def memory_info(device):
    """TorchTPU memory statistics, if the backend exposes them."""
    try:
        stats = torch.device(device).memory_stats()  # type: ignore[attr-defined]
        return {"total": int(stats.get("bytes_limit", 0)), "allocated": int(stats.get("bytes_used", 0))}
    except Exception:
        return {"total": 0, "allocated": 0}


__all__ = ["is_tpu", "is_lazy", "mark_step", "import_backend", "memory_info"]
