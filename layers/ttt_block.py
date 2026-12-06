"""TTT-Linear fast-weight layers with growth, gating and norm clamping.

Mechanics
---------
A TTT block holds a per-sequence fast-weight matrix ``W_fast`` of shape
``[B, D, D]``.  Keys and values are projections of a pre-RMSNormed hidden
state; the fast weights learn a self-supervised key -> value map with one
gradient step on ``||W_fast k - v||^2`` per causal micro-chunk::

    pred   = W_fast @ k
    error  = pred - v
    dW     = error @ k^T / C
    W_fast = forget * W_fast - lr * dW
    W_fast = W_fast / clamp(||W_fast||_F / sqrt(D), min=1.0)

Causality: the read-out for a micro-chunk is produced *before* that chunk
updates the fast weights.  Token ``t`` therefore only ever sees the state
accumulated from tokens strictly before its own micro-chunk, plus its own
token-local projections.  The state is detached when returned, so streaming
can continue over an unbounded horizon without graph growth.

Stability: fast-weight arithmetic is done in float32, the forget gate lives
in [0.98, 0.995], and the Frobenius clip bounds ||W_fast||_F <= sqrt(D) at
every step.  Q and K are L2-normalised (QK-norm) so the update magnitude is
independent of the layer width.

Growth: all projections are zero-padded on new input columns and random on
new output rows (muP scaled).  Together with the frozen RMSNorm statistics
this makes ``widen_dimensions`` an exact identity at the logits, while the
new lanes are immediately non-degenerate.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .norms_and_mup import RMSNorm, grow_linear, mup_init_, mup_std


def init_fast_state(batch: int, dim: int, device, seed: Optional[int] = None) -> torch.Tensor:
    """Random muP-scaled fast-weight state, kept in float32 for stability."""
    if seed is None:
        w = torch.randn(batch, dim, dim, device=device, dtype=torch.float32)
    else:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        w = torch.randn(batch, dim, dim, generator=g, dtype=torch.float32).to(device)
    return w * (1.0 / math.sqrt(dim))


def pad_fast_state(state: torch.Tensor, new_dim: int) -> torch.Tensor:
    """Zero-pad ``[B, D, D]`` fast weights to ``[B, new_dim, new_dim]``."""
    if state.shape[-1] == new_dim and state.shape[-2] == new_dim:
        return state
    b, d, _ = state.shape
    out = state.new_zeros((b, new_dim, new_dim))
    out[:, :d, :d] = state
    return out


class StabilizedGrowableTTTBlock(nn.Module):
    """Linear-complexity TTT layer with bounded fast-weight updates."""

    def __init__(self, dim: int, cfg) -> None:
        super().__init__()
        self.dim = int(dim)
        self.chunk_size = int(cfg.ttt_chunk_size)
        self.inner_lr = float(cfg.inner_lr)
        self.forget_min = float(cfg.forget_min)
        self.forget_max = float(cfg.forget_max)
        self.next_target = bool(getattr(cfg, 'ttt_next_target', False))

        # Content-based retrieval branch.  TTT is a linear associative
        # memory; a local causal attention read gives it an exact copy path
        # without removing the unbounded fast-weight state.
        self.retrieval_window = int(getattr(cfg, 'retrieval_window', 0))
        self.retrieval_alpha_init = float(getattr(cfg, 'retrieval_alpha_init', 0.0))
        requested_head_dim = int(getattr(cfg, 'retrieval_head_dim', 64))
        # Small debug models use 16-wide heads so that common odd growth plans
        # (32 -> 48 -> 64 -> 96) remain head-divisible.  Full-size models use
        # 64-wide heads.
        preferred = (16,) if dim < 64 else (requested_head_dim, 64, 32, 16, 8)
        self.retrieval_head_dim = preferred[0]
        if dim % self.retrieval_head_dim != 0:
            for hd in preferred:
                if dim % hd == 0:
                    self.retrieval_head_dim = hd
                    break
            else:
                self.retrieval_head_dim = dim
        self.retrieval_enabled = self.retrieval_window > 0
        self._retrieval_mask = None
        self._retrieval_mask_key = None

        self.norm = RMSNorm(dim, cfg.norm_eps)
        self.register_buffer("qk_core_dim", torch.tensor(int(dim), dtype=torch.long), persistent=True)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.out_norm = RMSNorm(dim, cfg.norm_eps)
        # Dedicated retrieval projections: sharing q/k/v with the fast-weight
        # objective forces one set of features to serve two different
        # gradients (next-byte prediction vs. exact content lookup).  Keeping
        # them separate is slightly larger but makes copy retrieval learnable.
        self.retrieval_q = nn.Linear(dim, dim, bias=False)
        self.retrieval_k = nn.Linear(dim, dim, bias=False)
        self.retrieval_v = nn.Linear(dim, dim, bias=False)
        self.retrieval_out = nn.Linear(dim, dim, bias=False)
        self.retrieval_norm = RMSNorm(dim, cfg.norm_eps)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.alpha_init = float(getattr(cfg, 'alpha_init', 0.0))
        # Independent gate: retrieval must stay alive even when the original
        # zero-init TTT residual gate is still cold.
        self.retrieval_alpha = nn.Parameter(torch.zeros(1))
        self.retrieval_log_scale = nn.Parameter(torch.zeros(1))
        self.retrieval_scale_init = float(getattr(cfg, 'retrieval_scale_init', 4.0))
        # sigmoid(0) places the gate mid-range: (0.98 + 0.995) / 2
        self.forget_logit = nn.Parameter(torch.zeros(1))
        self.reset_parameters()

    # ------------------------------------------------------------------
    def reset_parameters(self) -> None:
        for lin in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.out_proj,
            self.retrieval_q,
            self.retrieval_k,
            self.retrieval_v,
            self.retrieval_out,
        ):
            mup_init_(lin.weight)
        nn.init.constant_(self.alpha, self.alpha_init)
        nn.init.constant_(self.retrieval_alpha, self.retrieval_alpha_init)
        nn.init.constant_(
            self.retrieval_log_scale,
            math.log(max(1e-3, self.retrieval_scale_init) * math.sqrt(self.retrieval_head_dim)),
        )
        nn.init.zeros_(self.forget_logit)

    def forget_gate(self) -> torch.Tensor:
        return self.forget_min + (self.forget_max - self.forget_min) * torch.sigmoid(
            self.forget_logit
        )

    @staticmethod
    def _clip_fast_norm(w: torch.Tensor) -> torch.Tensor:
        """``W / clamp(||W||_F / sqrt(D), min=1.0)`` (differentiable)."""
        dim = w.shape[-1]
        fro = w.flatten(1).norm(p=2, dim=1) / math.sqrt(dim)
        scale = fro.clamp_min(1.0).view(-1, 1, 1)
        return w / scale

    def _prepare_state(self, fast_state: Optional[torch.Tensor], batch: int, dim: int, device) -> torch.Tensor:
        if fast_state is None or fast_state.shape[0] != batch:
            return init_fast_state(batch, dim, device)
        w = fast_state.detach().float()
        if w.shape[-1] != dim:
            w = pad_fast_state(w, dim)
        return w

    def _retrieval_read(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ref: torch.Tensor,
    ) -> torch.Tensor:
        """Causal windowed content attention, multi-head with fixed head_dim.

        The fixed per-head width is what makes widening exact: old heads keep
        their coordinates and scores, new heads are appended, and the shared
        output projection has zero new input columns until it is trained.
        """
        b, t, d = q.shape
        hd = int(self.retrieval_head_dim)
        heads = max(1, d // hd)
        qh = q.float().view(b, t, heads, hd).transpose(1, 2)
        kh = k.float().view(b, t, heads, hd).transpose(1, 2)
        vh = v.float().view(b, t, heads, hd).transpose(1, 2)
        qh = F.normalize(qh, dim=-1, eps=1e-6)
        kh = F.normalize(kh, dim=-1, eps=1e-6)
        # Learnable inverse-temperature.  SDPA adds 1/sqrt(hd); multiplying
        # here makes the effective logit range ~scale_init (4 nats).
        qh = qh * self.retrieval_log_scale.clamp(-2.0, 6.0).exp()

        key = (t, int(self.retrieval_window), q.device)
        if self._retrieval_mask is None or self._retrieval_mask_key != key:
            mask = torch.ones((t, t), dtype=torch.bool, device=q.device).tril()
            if 0 < self.retrieval_window < t:
                mask = mask.triu(diagonal=-(self.retrieval_window - 1))
            self._retrieval_mask = mask
            self._retrieval_mask_key = key
        mask = self._retrieval_mask

        if q.device.type == "xla":
            # PyTorch/XLA support for fused SDPA varies by release.  The
            # explicit path is compile-friendly and keeps the same math.
            scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(hd)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            attn = torch.matmul(torch.softmax(scores, dim=-1), vh)
        else:
            attn = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=mask, dropout_p=0.0, is_causal=False
            )
        attn = attn.transpose(1, 2).reshape(b, t, d)
        return attn.to(dtype=ref.dtype)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        fast_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        batch, seq_len, dim = x.shape
        w = self._prepare_state(fast_state, batch, dim, x.device)
        compute_dtype = x.dtype

        h = self.norm(x)
        # QK-norm over the *creation width*: padding with new coordinates must
        # not rescale the old key/query directions (keeps growth exact) while
        # new coordinates still carry fresh capacity.
        core = max(1, min(int(self.qk_core_dim.item()), dim))
        q_raw = self.q_proj(h)
        k_raw = self.k_proj(h)
        v_raw = self.v_proj(h)
        q = q_raw.float()
        k = k_raw.float()
        q = q / q[..., :core].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        k = k / k[..., :core].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v = v_raw.float()

        retrieval = None
        if self.retrieval_enabled:
            rq = self.retrieval_q(h)
            rk = self.retrieval_k(h)
            rv = self.retrieval_v(h)
            retrieval = self._retrieval_read(rq, rk, rv, x)
            retrieval = self.retrieval_out(retrieval.to(self.retrieval_out.weight.dtype))

        forget = self.forget_gate().float()
        lr = self.inner_lr
        outputs = []
        update_energy = x.new_zeros(())

        for start in range(0, seq_len, self.chunk_size):
            stop = min(start + self.chunk_size, seq_len)
            kc = k[:, start:stop]
            qc = q[:, start:stop]
            vc = v[:, start:stop]

            # Read-out uses the state from *before* this chunk: strictly causal.
            pred = torch.einsum("bde,bce->bcd", w, kc)
            read = torch.einsum("bde,bce->bcd", w, qc)
            outputs.append(read.to(compute_dtype))

            # Self-supervised fast-weight step (kept differentiable so that
            # k_proj / v_proj learn from the memory objective as well).
            if self.next_target:
                # Label is the *next* position's value.  The read above used
                # the pre-chunk state, so no future token leaks into it; the
                # shifted label only affects later reads.
                if stop < seq_len:
                    vc_label = v[:, start + 1 : stop + 1]
                else:
                    vc_label = torch.cat([v[:, start + 1 : stop], v[:, stop - 1 : stop]], dim=1)
            else:
                vc_label = vc
            error = pred - vc_label
            grad = torch.einsum("bcd,bce->bde", error, kc) * (1.0 / max(kc.shape[1], 1))
            if core < dim:
                # Keep the growth block-triangular: new coordinates may read
                # from old ones, but never write back into the old memory
                # rows.  This is what makes widening exactly function
                # preserving while keeping the new lanes alive.
                mask = torch.ones((dim, dim), device=grad.device, dtype=grad.dtype)
                mask[:core, core:] = 0.0
                grad = grad * mask
            w_next = forget * w - lr * grad
            w_next = self._clip_fast_norm(w_next)
            with torch.no_grad():
                update_energy = update_energy + (w_next.detach() - w.detach()).pow(2).sum().sqrt() / math.sqrt(dim)
            w = w_next

        read = torch.cat(outputs, dim=1)
        delta = self.out_norm(read)
        delta = self.out_proj(delta.to(self.out_proj.weight.dtype))
        out = x + self.alpha.to(compute_dtype) * delta.to(compute_dtype)
        if retrieval is not None:
            # Retrieval gets its own residual gate.  Keeping it inside the
            # TTT alpha gate would silently disable content lookup whenever
            # the fast-weight path was cold (alpha=0), which is exactly the
            # regime a fresh model starts in.
            retrieval = self.retrieval_norm(retrieval)
            out = out + self.retrieval_alpha.to(compute_dtype) * retrieval.to(compute_dtype)

        with torch.no_grad():
            w_norm = w.detach().flatten(1).norm(p=2, dim=1).mean() / math.sqrt(dim)
        metrics = {
            "fast_weight_norm": w_norm.detach(),
            "fast_update_norm": update_energy.detach(),
            "forget": forget.detach(),
            "retrieval_alpha": self.retrieval_alpha.detach(),
        }
        return out, w.detach(), metrics

    # ------------------------------------------------------------------
    def widen_dimensions(self, new_dim: int, optimizer=None) -> None:
        """Exact, function-preserving growth of the TTT layer."""
        if new_dim <= self.dim:
            return
        if self.retrieval_enabled and new_dim % self.retrieval_head_dim != 0:
            raise ValueError(
                f"new_dim={new_dim} is not divisible by retrieval_head_dim="
                f"{self.retrieval_head_dim}; choose a compatible width plan"
            )
        self.norm.widen(new_dim, optimizer=optimizer)
        for lin in (
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.out_proj,
            self.retrieval_q,
            self.retrieval_k,
            self.retrieval_v,
            self.retrieval_out,
        ):
            grow_linear(lin, new_in=new_dim, new_out=new_dim, optimizer=optimizer)
        self.out_norm.widen(new_dim, optimizer=optimizer)
        self.retrieval_norm.widen(new_dim, optimizer=optimizer)
        self.dim = int(new_dim)


class StabilizedMLPBlock(nn.Module):
    """Pre-norm SwiGLU-free MLP residual with a zero-initialised alpha gate."""

    def __init__(self, dim: int, cfg) -> None:
        super().__init__()
        self.dim = int(dim)
        hidden = max(8, int(round(cfg.mlp_ratio * dim)))
        self.hidden = hidden
        self.norm = RMSNorm(dim, cfg.norm_eps)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.out_norm = RMSNorm(dim, cfg.norm_eps)
        self.act = nn.SiLU()
        self.alpha = nn.Parameter(torch.zeros(1))
        self.alpha_init = float(getattr(cfg, 'alpha_init', 0.0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        mup_init_(self.w1.weight)
        mup_init_(self.w2.weight)
        nn.init.constant_(self.alpha, self.alpha_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.w2(self.act(self.w1(self.norm(x))))
        delta = self.out_norm(delta)
        return x + self.alpha.to(x.dtype) * delta.to(x.dtype)

    def widen_dimensions(self, new_dim: int, optimizer=None) -> None:
        if new_dim <= self.dim:
            return
        self.norm.widen(new_dim, optimizer=optimizer)
        grow_linear(self.w1, new_in=new_dim, new_out=None, optimizer=optimizer, random_new_rows=False)
        grow_linear(self.w2, new_in=None, new_out=new_dim, optimizer=optimizer)
        self.out_norm.widen(new_dim, optimizer=optimizer)
        self.dim = int(new_dim)


class TTTMLPBlock(nn.Module):
    """A TTT sub-layer followed by an MLP, with freeze / offload support."""

    def __init__(self, dim: int, cfg, alpha_init: Optional[float] = None) -> None:
        super().__init__()
        self.ttt = StabilizedGrowableTTTBlock(dim, cfg)
        self.mlp = StabilizedMLPBlock(dim, cfg)
        if alpha_init is not None:
            with torch.no_grad():
                self.ttt.alpha.fill_(float(alpha_init))
                self.mlp.alpha.fill_(float(alpha_init))
        self.dim = int(dim)
        self.frozen = False
        self._offloaded = False
        self._frozen_dtype: Optional[torch.dtype] = None

    # ------------------------------------------------------------------
    def _forward_impl(self, x: torch.Tensor, fast_state: Optional[torch.Tensor]):
        x, fast_state, metrics = self.ttt(x, fast_state)
        x = self.mlp(x)
        return x, fast_state, metrics

    def forward(
        self,
        x: torch.Tensor,
        fast_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if self._offloaded:
            device, dtype = x.device, x.dtype
            target_dtype = self._frozen_dtype if self._frozen_dtype is not None else torch.float32
            state_cpu = fast_state.to("cpu") if fast_state is not None else None
            with torch.no_grad():
                out, new_state, metrics = self._forward_impl(
                    x.detach().to("cpu", target_dtype), state_cpu
                )
            return out.to(device=device, dtype=dtype), new_state.to(device), metrics

        if self._frozen_dtype is not None and x.dtype != self._frozen_dtype:
            out, new_state, metrics = self._forward_impl(x.to(self._frozen_dtype), fast_state)
            return out.to(dtype=x.dtype), new_state, metrics

        return self._forward_impl(x, fast_state)

    # ------------------------------------------------------------------
    def widen_dimensions(self, new_dim: int, optimizer=None) -> None:
        self.ttt.widen_dimensions(new_dim, optimizer=optimizer)
        self.mlp.widen_dimensions(new_dim, optimizer=optimizer)
        self.dim = int(new_dim)

    @torch.no_grad()
    def freeze(
        self,
        dtype: Optional[torch.dtype] = None,
        offload: bool = False,
    ) -> None:
        """Freeze parameters, optionally compress to fp16/bf16 and/or offload."""
        self.frozen = True
        for p in self.parameters():
            p.requires_grad_(False)
            p.grad = None
        device_type = next(self.parameters()).device.type
        if dtype is not None and device_type in ("cuda", "xla"):
            self.to(dtype=dtype)
            self._frozen_dtype = dtype
        if offload:
            # CPU has no reliable fp16 GEMM path; offloaded blocks run in
            # fp32 on the host (RAM, unlike VRAM, is not the bottleneck).
            self.to("cpu", dtype=torch.float32)
            self._frozen_dtype = torch.float32
            self._offloaded = True

    def unfreeze(self) -> None:
        """Only used by tests / debugging; the policy never unfreezes."""
        self.frozen = False
        self._offloaded = False
        self._frozen_dtype = None
        for p in self.parameters():
            p.requires_grad_(True)


__all__ = [
    "StabilizedGrowableTTTBlock",
    "StabilizedMLPBlock",
    "TTTMLPBlock",
    "init_fast_state",
    "pad_fast_state",
]