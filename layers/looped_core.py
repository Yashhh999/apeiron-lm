"""Recurrent-depth reasoning core with an adaptive halting gate (ACT).

A single token-wise reasoning block is re-applied up to ``K_max`` times::

    h_{k+1} = h_k + alpha * block(h_k)
    p_k     = sigmoid(halt_head(RMSNorm(h_{k+1})))
    w_k     = p_k * prod_{j<k}(1 - p_j)
    out     = sum_k w_k * h_{k+1} + (1 - sum_k w_k) * h_{K}

The block is token-wise (no cross-token mixing) which keeps every loop
iteration strictly causal.  Sequence mixing is the job of the TTT layers.
In training the full ponder-cost weighted mixture is kept differentiable and
iterations stop early once the expected halt probability is saturated; at
inference we stop as soon as every token has crossed ``halt_threshold``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from .norms_and_mup import RMSNorm, grow_linear, grow_param_, mup_init_


class ReasoningBlock(nn.Module):
    """Shared depth-recurrent block: pre-norm MLP with a zero-init gate."""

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
        mup_init_(self.w1.weight)
        mup_init_(self.w2.weight)
        nn.init.constant_(self.alpha, float(getattr(cfg, 'alpha_init', 0.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.w2(self.act(self.w1(self.norm(x))))
        delta = self.out_norm(delta)
        return x + self.alpha.to(x.dtype) * delta.to(x.dtype)

    def widen_dimensions(self, new_dim: int, optimizer=None) -> None:
        if new_dim <= self.dim:
            return
        self.norm.widen(new_dim, optimizer=optimizer)
        grow_linear(self.w1, new_in=new_dim, optimizer=optimizer, random_new_rows=False)
        grow_linear(self.w2, new_out=new_dim, optimizer=optimizer)
        self.out_norm.widen(new_dim, optimizer=optimizer)
        self.dim = int(new_dim)


class LoopedReasoningCore(nn.Module):
    """Adaptive-computation-time loop around one shared reasoning block."""

    def __init__(self, dim: int, cfg) -> None:
        super().__init__()
        self.dim = int(dim)
        self.max_steps = int(cfg.K_max)
        self.halt_threshold = float(cfg.halt_threshold)
        self.adaptive_train = bool(cfg.adaptive_loop_train)
        self.min_steps = int(getattr(cfg, 'loop_min_steps', 1))
        self.use_step_embed = bool(getattr(cfg, 'loop_step_embed', True))
        self.step_embed_init = float(getattr(cfg, 'loop_step_embed_init', 0.01))

        self.block = ReasoningBlock(dim, cfg)
        self.halt_norm = RMSNorm(dim, cfg.norm_eps)
        self.halt_head = nn.Linear(dim, 1, bias=True)
        mup_init_(self.halt_head.weight, gain=0.5)
        nn.init.constant_(self.halt_head.bias, float(getattr(cfg, 'halt_bias_init', 0.0)))
        self.step_embed = nn.Parameter(torch.zeros(self.max_steps, dim))
        if self.use_step_embed and self.step_embed_init > 0:
            nn.init.normal_(self.step_embed, mean=0.0, std=self.step_embed_init)

    def widen_dimensions(self, new_dim: int, optimizer=None) -> None:
        if new_dim <= self.dim:
            return
        self.block.widen_dimensions(new_dim, optimizer=optimizer)
        self.halt_norm.widen(new_dim, optimizer=optimizer)
        grow_linear(self.halt_head, new_in=new_dim, optimizer=optimizer, random_new_rows=False)
        if new_dim > self.step_embed.shape[1]:
            new_embed = self.step_embed.new_zeros((self.max_steps, new_dim))
            new_embed[:, : self.step_embed.shape[1]] = self.step_embed.detach()
            grow_param_(self.step_embed, new_embed, optimizer=optimizer)
        self.dim = int(new_dim)

    def forward(
        self,
        x: torch.Tensor,
        training: Optional[bool] = None,
        halt_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if training is None:
            training = self.training
        threshold = float(halt_threshold if halt_threshold is not None else self.halt_threshold)

        batch, seq_len, _ = x.shape
        h = x
        cumulative = x.new_zeros(batch, seq_len, 1)
        out = torch.zeros_like(x)
        ponder = x.new_zeros(())
        entropy_sum = x.new_zeros(())
        expected_steps = x.new_zeros(())
        executed = 0

        for step in range(self.max_steps):
            step_vec = self.step_embed[step].to(dtype=x.dtype) if self.use_step_embed else None
            h_in = h + step_vec if step_vec is not None else h
            h = self.block(h_in)
            halt_in = h + step_vec if step_vec is not None else h
            halt_prob = torch.sigmoid(self.halt_head(self.halt_norm(halt_in)))
            p = halt_prob.clamp(1e-6, 1.0 - 1e-6)
            entropy = -(p * p.log() + (1.0 - p) * (1.0 - p).log()).mean()
            entropy_sum = entropy_sum + entropy
            weight = halt_prob * (1.0 - cumulative)
            out = out + weight * h
            cumulative = cumulative + weight
            ponder = ponder + (1.0 - cumulative).mean()
            expected_steps = expected_steps + weight.mean() * float(step + 1)
            executed = step + 1

            if not training:
                if (step + 1) < self.min_steps:
                    continue
                if float(cumulative.min().detach()) >= threshold:
                    break
            elif self.adaptive_train and (step + 1) >= max(2, self.min_steps):
                if float(cumulative.detach().mean()) >= 0.995:
                    break

        out = out + (1.0 - cumulative) * h
        # Any residual halting mass is computed at the final executed depth,
        # so the expectation must include it (otherwise it can dip below 1).
        expected_steps = expected_steps + (1.0 - cumulative.detach()).mean() * float(executed)
        metrics = {
            "average_loop_steps": expected_steps.detach(),
            "ponder_loss": ponder,
            "loop_executed": torch.tensor(float(executed), device=x.device),
            "halt_probability": halt_prob.detach().mean(),
            "halt_entropy": (entropy_sum / max(1, executed)).detach(),
        }
        return out, metrics


__all__ = ["LoopedReasoningCore", "ReasoningBlock"]