"""Stability primitives: growable RMSNorm, muP init, and optimiser surgery.

The whole growth story hinges on two invariants implemented here:

1. **RMSNorm statistics are frozen at the layer's creation width.**  A
   residual stream that is zero-padded to a wider dimension therefore keeps
   the *exact* normalisation scale of its old coordinates.  (Normalising over
   the new zero-padded coordinates would rescale every activation by
   sqrt(D_old / D_new), destroying function preservation.)
2. **AdamW state is resized, never reset.**  Parameters are grown *in place*
   (``param.data = new_tensor``) so the optimiser's ``exp_avg`` /
   ``exp_avg_sq`` buffers are still keyed by the same object; the buffers are
   then zero-padded to the new shape.

muP: weights are initialised with std ``1 / sqrt(fan_in)`` and matrix-group
learning rates are scaled by ``width_ref / width`` on every widening event.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn


# ---------------------------------------------------------------------------
# muP helpers
# ---------------------------------------------------------------------------

def mup_std(fan_in: int, gain: float = 1.0) -> float:
    """Maximal-update parameterisation init std."""
    return float(gain) / math.sqrt(max(int(fan_in), 1))


@torch.no_grad()
def mup_init_(tensor: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Normal(0, gain^2 / fan_in) initialisation for a linear weight."""
    fan_in = tensor.shape[-1] if tensor.ndim >= 1 else 1
    tensor.normal_(0.0, mup_std(fan_in, gain))
    return tensor


def mup_lr_scale(width: int, ref_width: int) -> float:
    """Learning-rate multiplier required by muP when the width changes."""
    return float(ref_width) / float(max(width, 1))


# ---------------------------------------------------------------------------
# Growable RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """RMSNorm with a *frozen* normalisation width.

    ``core_dim`` is the number of coordinates that participate in the RMS
    statistic.  It is fixed when the norm is created and survives widening,
    which makes zero-padding a residual stream exactly function preserving.
    """

    def __init__(self, dim: int, eps: float = 1e-6, core_dim: Optional[int] = None) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(int(dim)))
        self.register_buffer(
            "core_dim",
            torch.tensor(int(core_dim if core_dim is not None else dim), dtype=torch.long),
            persistent=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        core = int(self.core_dim.item())
        core = max(1, min(core, x.shape[-1]))
        xf = x.float()
        var = xf[..., :core].pow(2).mean(dim=-1, keepdim=True)
        scaled = xf * torch.rsqrt(var + self.eps)
        out = scaled * self.weight.float()
        return out.to(x.dtype)

    @torch.no_grad()
    def widen(self, new_dim: int, optimizer=None, pad_value: float = 1.0) -> None:
        """Pad the scale vector with 1s (a neutral multiplier)."""
        if new_dim <= self.dim:
            return
        new_weight = torch.full((new_dim,), float(pad_value), dtype=torch.float32)
        new_weight[: self.dim] = self.weight.detach().float().cpu()
        grow_param_(self.weight, new_weight, optimizer=optimizer)
        self.dim = int(new_dim)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, core_dim={int(self.core_dim.item())}, eps={self.eps}"


# ---------------------------------------------------------------------------
# Parameter growth primitives
# ---------------------------------------------------------------------------

def _resize_tensor(t: torch.Tensor, new_shape: Sequence[int]) -> torch.Tensor:
    """Zero-pad a state tensor into ``new_shape`` (top-left aligned)."""
    if tuple(t.shape) == tuple(new_shape):
        return t
    if t.ndim != len(new_shape):
        return t.new_zeros(tuple(int(s) for s in new_shape))
    out = t.new_zeros(tuple(int(s) for s in new_shape))
    lims = [min(int(a), int(b)) for a, b in zip(t.shape, new_shape)]
    if all(lim > 0 for lim in lims):
        src = tuple(slice(0, lim) for lim in lims)
        out[src] = t[src]
    return out


def _resize_optimizer_state(optimizer, param: nn.Parameter, new_shape: Sequence[int]) -> None:
    """Pad AdamW moment buffers for ``param``; never discard their history."""
    if optimizer is None:
        return
    resize = getattr(optimizer, "resize_param_state", None)
    if resize is not None:
        resize(param, tuple(int(s) for s in new_shape))
        return
    # Fallback for a plain torch.optim.Optimizer.
    state = optimizer.state.get(param)  # type: ignore[attr-defined]
    if not state:
        return
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        value = state.get(key)
        if torch.is_tensor(value):
            state[key] = _resize_tensor(value, new_shape)


@torch.no_grad()
def grow_param_(param: nn.Parameter, new_data: torch.Tensor, optimizer=None) -> nn.Parameter:
    """Grow ``param`` in place so that its optimiser state survives.

    The ``Parameter`` object identity is preserved, which is what keeps
    AdamW's per-parameter buffers attached.  Buffers are resized to the new
    shape with zero padding.
    """
    new_data = new_data.to(device=param.device, dtype=param.dtype).detach()
    if tuple(new_data.shape) != tuple(param.shape):
        _resize_optimizer_state(optimizer, param, new_data.shape)
    # ``param.data = ...`` leaves stale shape metadata in the autograd cache on
    # some torch builds; ``set_`` updates the Parameter in place reliably.
    param.set_(new_data)
    return param


@torch.no_grad()
def grow_linear(
    linear: nn.Linear,
    new_in: Optional[int] = None,
    new_out: Optional[int] = None,
    optimizer=None,
    random_new_rows: bool = True,
    new_row_gain: float = 1.0,
) -> None:
    """Function-preserving linear growth.

    * new **input** columns are zero (old outputs are unchanged);
    * new **output** rows are muP-random, so the new residual lanes are
      immediately alive while their effect stays strictly inside the new
      coordinates (which downstream old coordinates cannot read because all
      their new input columns are zero).
    """
    weight = linear.weight
    out_old, in_old = weight.shape
    out_new = int(new_out if new_out is not None else out_old)
    in_new = int(new_in if new_in is not None else in_old)
    if out_new == out_old and in_new == in_old:
        return
    if out_new < out_old or in_new < in_old:
        raise ValueError("grow_linear only supports growing dimensions")

    new_weight = weight.new_zeros((out_new, in_new))
    new_weight[:out_old, :in_old] = weight.detach()
    if out_new > out_old and random_new_rows:
        rows = torch.randn(
            (out_new - out_old, in_new), device=weight.device, dtype=torch.float32
        ) * mup_std(in_new, new_row_gain)
        new_weight[out_old:] = rows.to(dtype=weight.dtype)
    grow_param_(weight, new_weight, optimizer=optimizer)

    if linear.bias is not None:
        new_bias = linear.bias.new_zeros((out_new,))
        new_bias[:out_old] = linear.bias.detach()
        grow_param_(linear.bias, new_bias, optimizer=optimizer)


@torch.no_grad()
def grow_embedding(
    embedding: nn.Embedding, new_dim: int, optimizer=None
) -> None:
    """Widen embedding columns with zeros (old token representations exact)."""
    old = embedding.weight.detach()
    vocab, dim = old.shape
    if new_dim <= dim:
        return
    new_weight = embedding.weight.new_zeros((vocab, new_dim))
    new_weight[:, :dim] = old
    grow_param_(embedding.weight, new_weight, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Dynamic AdamW
# ---------------------------------------------------------------------------

class DynamicAdamW:
    """AdamW wrapper that tolerates parameter growth and new modules.

    ``resync`` rebuilds the parameter groups from the current model (picking
    up newly created layers / widened tensors and dropping frozen ones) while
    transplanting the moment buffers by parameter identity.  Growth methods
    must resize buffers *before* calling ``resync`` (see ``grow_param_``).
    """

    def __init__(
        self,
        model: nn.Module,
        base_lr: float,
        ref_width: int,
        weight_decay: float = 0.1,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        self.model = model
        self.base_lr = float(base_lr)
        self.ref_width = int(ref_width)
        self.weight_decay = float(weight_decay)
        self.betas = tuple(betas)
        self.eps = float(eps)
        self._factor = 1.0
        self._optimizer = self._build_optimizer()

    # -- construction --------------------------------------------------
    def _groups(self) -> List[Dict]:
        if not hasattr(self.model, "build_param_groups"):
            raise TypeError("DynamicAdamW requires a model with build_param_groups()")
        specs = self.model.build_param_groups(self.base_lr, self.ref_width, self.weight_decay)
        groups = []
        for spec in specs:
            params = [p for p in spec["params"] if p.requires_grad]
            if not params:
                continue
            groups.append({
                "params": params,
                "name": str(spec.get("name", "group")),
                "base_lr": float(spec["base_lr"]),
                "lr": float(spec["base_lr"]) * self._factor,
                "weight_decay": float(spec["weight_decay"]),
            })
        return groups

    def _build_optimizer(self) -> torch.optim.Optimizer:
        groups = self._groups()
        if not groups:
            raise RuntimeError("no trainable parameters to optimise")
        return torch.optim.AdamW(
            groups,
            lr=self.base_lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            foreach=False,
        )

    # -- public API ----------------------------------------------------
    @property
    def optimizer(self) -> torch.optim.Optimizer:
        return self._optimizer

    @property
    def param_groups(self):
        return self._optimizer.param_groups

    def resync(self) -> None:
        """Re-attach to the (possibly grown) model, keeping all moment state."""
        old_state = self._optimizer.state
        new_opt = self._build_optimizer()
        live = {id(p) for group in new_opt.param_groups for p in group["params"]}
        new_opt.state = defaultdict(dict, {p: s for p, s in old_state.items() if id(p) in live})
        self._optimizer = new_opt
        self.apply_lr_factor(self._factor)

    def resize_param_state(self, param: nn.Parameter, new_shape: Sequence[int]) -> None:
        state = self._optimizer.state.get(param)
        if not state:
            return
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if torch.is_tensor(value) and tuple(value.shape) != tuple(new_shape):
                state[key] = _resize_tensor(value, new_shape)

    def apply_lr_factor(self, factor: float) -> None:
        """Set per-group lr = muP base lr * schedule factor."""
        self._factor = float(factor)
        for group in self._optimizer.param_groups:
            group["lr"] = float(group["base_lr"]) * self._factor

    def drop_state(self, params: Iterable[torch.nn.Parameter]) -> None:
        for p in params:
            self._optimizer.state.pop(p, None)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        return self._optimizer.step(closure=closure)

    def state_dict(self) -> Dict:
        return self._optimizer.state_dict()

    def load_state_dict(self, state_dict: Dict) -> None:
        self._optimizer.load_state_dict(state_dict)

    # convenience
    def __getattr__(self, item: str):
        if item in {"_optimizer", "model"} or item.startswith("__"):
            raise AttributeError(item)
        opt = self.__dict__.get("_optimizer")
        if opt is not None and hasattr(opt, item):
            return getattr(opt, item)
        raise AttributeError(item)


def zero_infinity_norm_clip(params: Iterable[torch.nn.Parameter], max_norm: float) -> float:
    """Clip gradients, returning the pre-clip global norm (0 when absent)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.nn.utils.clip_grad_norm_(grads, max_norm)
    return float(total.detach().cpu() if torch.is_tensor(total) else total)


__all__ = [
    "RMSNorm",
    "mup_std",
    "mup_init_",
    "mup_lr_scale",
    "grow_param_",
    "grow_linear",
    "grow_embedding",
    "DynamicAdamW",
    "zero_infinity_norm_clip",
]