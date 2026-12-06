"""InfiniteAdaptiveLM: TTT + looped reasoning + progressive expansion.

Residual stream layout::

    tokens -> sinusoidal -> [TTT+MLP] x L -> looped core -> final norm
           -> LM head (+ zero-gated width-expansion head)

Every block enters through ``x + alpha * block(x)`` with ``alpha = 0``.  This
single rule gives us:

* inserted depth layers are exact identities at birth,
* the widened residual branch of the LM head is exact at birth,
* newly created modules are trainable (their branch output is non-zero, so
  ``dL/dalpha != 0`` even though the residual contribution is exactly 0).

Width growth is function preserving:

* embeddings / input columns grow with **zeros**;
* new output rows of residual writers grow with **muP-random** values;
* RMSNorm keeps normalising over its creation width (see norms_and_mup);
* fast-weight states are zero-padded and grown in place;
* the widened part of the LM head is a zero-gated ``HeadExpansion`` branch.

The PNE manager watches VRAM and freezes the oldest layers (optionally
casting them to fp16 and/or offloading) so optimiser memory stays proportional
to the newest, still-learning part of the network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from accelerator import empty_cache, is_xla, mark_step, memory_info
from config import GrowthConfig, ModelConfig
from layers.norms_and_mup import RMSNorm, grow_embedding, grow_linear, mup_init_
from layers.looped_core import LoopedReasoningCore
from layers.ttt_block import TTTMLPBlock


@dataclass
class ModelOutput:
    """Return value of :meth:`InfiniteAdaptiveLM.forward`."""

    logits: torch.Tensor
    hidden: torch.Tensor
    loss: Optional[torch.Tensor]
    lm_loss: Optional[torch.Tensor]
    ponder_loss: torch.Tensor
    critic_loss: Optional[torch.Tensor]
    fast_state: Dict[str, torch.Tensor]
    metrics: Dict[str, object] = field(default_factory=dict)


class CriticHead(nn.Module):
    """Lightweight verifier scoring how reliable the model's own prediction is."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.norm = RMSNorm(dim, eps)
        self.proj = nn.Linear(dim, 1, bias=True)
        mup_init_(self.proj.weight, gain=0.1)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(hidden)).squeeze(-1)

    def widen_dimensions(self, new_dim: int, optimizer=None) -> None:
        if new_dim <= self.dim:
            return
        self.norm.widen(new_dim, optimizer=optimizer)
        grow_linear(self.proj, new_in=new_dim, optimizer=optimizer, random_new_rows=False)
        self.dim = int(new_dim)


class HeadExpansion(nn.Module):
    """Zero-gated low-rank read-out of the widened residual coordinates.

    The bias is initialised to a tiny non-zero value on purpose: it makes
    ``d(loss)/d(alpha)`` non-zero at insertion (while alpha stays 0), so the
    gate is guaranteed to awake instead of being a dead zero branch.
    """

    def __init__(self, in_dim: int, vocab_size: int, device=None) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.proj = nn.Linear(in_dim, vocab_size, bias=True)
        mup_init_(self.proj.weight)
        nn.init.normal_(self.proj.bias, mean=0.0, std=0.02)
        self.alpha = nn.Parameter(torch.zeros(1))
        if device is not None:
            self.to(device)

    def forward(self, hidden: torch.Tensor, expansion_start: int) -> torch.Tensor:
        wide = hidden[..., expansion_start:]
        return self.alpha.to(hidden.dtype) * self.proj(wide).to(hidden.dtype)


class PNEManager:
    """Progressive Neural Expansion controller (width, depth, memory)."""

    def __init__(self, model: "InfiniteAdaptiveLM", growth: Optional[GrowthConfig] = None) -> None:
        self.model = model
        self.growth = growth if growth is not None else GrowthConfig()
        self.steps = 0
        self.events: List[Dict[str, object]] = []
        self._last_action: Optional[str] = None

    # -- planning -----------------------------------------------------
    def next_width(self) -> Optional[int]:
        return self.growth.next_width(self.model.d_model)

    def can_widen(self) -> bool:
        return self.next_width() is not None

    def can_add_layer(self) -> bool:
        return len(self.model.base_blocks) < self.growth.max_layers

    def can_grow(self) -> bool:
        return self.can_widen() or self.can_add_layer()

    def plan_action(self) -> Optional[str]:
        can_w, can_d = self.can_widen(), self.can_add_layer()
        if not can_w and not can_d:
            return None
        mode = self.growth.growth_mode
        if mode == "width_first":
            return "width" if can_w else "depth"
        if mode == "depth_first":
            return "depth" if can_d else "width"
        # alternate; width first is cheaper (exact, no new layer state)
        if self._last_action is None:
            return "width" if can_w else "depth"
        if self._last_action == "width":
            return "depth" if can_d else ("width" if can_w else None)
        return "width" if can_w else ("depth" if can_d else None)

    def grow(self, action: Optional[str] = None) -> Optional[Dict[str, object]]:
        action = action or self.plan_action()
        if action is None:
            return None
        before = (self.model.d_model, len(self.model.base_blocks))
        ok = False
        if action == "width":
            width = self.next_width()
            if width is not None:
                ok = self.model.widen_model(width)
        elif action == "depth":
            ok = self.model.add_layer()
        if not ok:
            return None
        self._last_action = action
        event = {
            "step": int(self.steps),
            "action": action,
            "old": {"d_model": before[0], "n_layers": before[1]},
            "new": {"d_model": self.model.d_model, "n_layers": len(self.model.base_blocks)},
            "params": self.model.parameter_count(),
        }
        self.events.append(event)
        return event

    # -- memory -------------------------------------------------------
    def vram_stats(self) -> Dict[str, float]:
        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            return {"allocated_gb": 0.0, "budget_gb": 0.0, "fraction": 0.0, "threshold_gb": 0.0}
        configured = float(self.growth.vram_budget_gb) * (1024 ** 3)
        info = memory_info(device)
        total = float(info["total"])
        allocated = float(info["allocated"])
        if total > 0:
            budget = min(total, configured) if configured > 0 else total
        else:
            # XLA memory info is not available on every runtime; keep the
            # configured TPU/GPU budget so growth checks remain meaningful.
            budget = configured
        if budget <= 0:
            budget = total
        threshold_gb = self.growth.vram_freeze_fraction * budget / (1024 ** 3)
        return {
            "allocated_gb": allocated / (1024 ** 3),
            "budget_gb": budget / (1024 ** 3),
            "fraction": allocated / max(budget, 1.0),
            "threshold_gb": threshold_gb,
        }

    def _freeze_dtype(self) -> Optional[torch.dtype]:
        return {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "none": None,
            None: None,
        }.get(self.growth.freeze_dtype, torch.float16)

    def freeze_oldest(self) -> bool:
        frozen = sum(1 for b in self.model.base_blocks if b.frozen)
        if frozen >= self.growth.max_frozen_layers:
            return False
        for block in self.model.base_blocks:
            if block.frozen:
                continue
            block.freeze(dtype=self._freeze_dtype(), offload=False)
            self.model._sync_optimizer(drop=block.parameters())
            empty_cache(next(self.model.parameters()).device)
            return True
        return False

    def offload_oldest(self) -> bool:
        for block in self.model.base_blocks:
            if block.frozen and not block._offloaded:
                block.to("cpu", dtype=torch.float32)
                block._frozen_dtype = torch.float32
                block._offloaded = True
                empty_cache(next(self.model.parameters()).device)
                return True
        return False

    def enforce_vram_budget(self) -> List[str]:
        actions: List[str] = []
        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            return actions
        if not (device.type == "cuda" or is_xla(device)):
            return actions
        stats = self.vram_stats()
        if stats["allocated_gb"] <= stats["threshold_gb"]:
            return actions
        if self.freeze_oldest():
            actions.append("freeze")
        stats = self.vram_stats()
        if stats["allocated_gb"] > stats["threshold_gb"] and self.growth.offload_frozen:
            if self.offload_oldest():
                actions.append("offload")
        return actions


class InfiniteAdaptiveLM(nn.Module):
    """TTT + recurrent depth + PNE + critic in one unified model."""

    def __init__(
        self,
        config: ModelConfig,
        growth_config: Optional[GrowthConfig] = None,
    ) -> None:
        super().__init__()
        self.cfg = config
        self.d_model = int(config.d_model)
        self._expansion_start = int(config.d_model)
        self._block_uid = 0
        self._optimizer = None

        self.token_emb = nn.Embedding(config.vocab_size, self.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.base_blocks = nn.ModuleList()
        for _ in range(config.n_layers):
            self._append_block(alpha_init=config.alpha_init)
        self.loop_core = LoopedReasoningCore(self.d_model, config)
        self.final_norm = RMSNorm(self.d_model, config.norm_eps)
        self.lm_head = nn.Linear(self.d_model, config.vocab_size, bias=False)
        self.head_expand: Optional[HeadExpansion] = None
        self.critic = CriticHead(self.d_model, config.norm_eps)

        self.register_buffer(
            "pos_freq",
            torch.exp(
                torch.arange(0, config.pos_encoding_dim, 2, dtype=torch.float32)
                * (-math.log(10000.0) / max(config.pos_encoding_dim, 2))
            ),
            persistent=False,
        )
        self.pos_dim = int(config.pos_encoding_dim)

        self._init_weights()
        self.pne = PNEManager(self, growth_config)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    def _append_block(self, alpha_init: Optional[float] = None) -> TTTMLPBlock:
        block = TTTMLPBlock(self.d_model, self.cfg, alpha_init=alpha_init)
        # add_layer() runs after the model has been moved to CUDA; a freshly
        # built block is on CPU, so place it alongside the embeddings first.
        block = block.to(
            device=self.token_emb.weight.device,
            dtype=self.token_emb.weight.dtype,
        )
        block.state_key = f"blk{self._block_uid}"
        self._block_uid += 1
        self.base_blocks.append(block)
        return block

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                mup_init_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.token_emb.weight.normal_(0.0, 1.0 / math.sqrt(self.d_model))

    # ------------------------------------------------------------------
    # optimizer plumbing
    # ------------------------------------------------------------------
    def attach_optimizer(self, optimizer) -> None:
        self._optimizer = optimizer

    def _sync_optimizer(self, drop: Optional[Iterable[nn.Parameter]] = None) -> None:
        if self._optimizer is None:
            return
        if drop is not None:
            self._optimizer.drop_state(list(drop))
        self._optimizer.resync()

    def build_param_groups(
        self, base_lr: float, ref_width: int, weight_decay: float = 0.1
    ) -> List[Dict]:
        """Group parameters by role; matrix groups obey the muP 1/width LR law."""
        d = max(int(self.d_model), 1)
        width_scale = float(ref_width) / float(d)
        buckets: Dict[str, List[nn.Parameter]] = {
            "embed": [], "ttt": [], "mlp": [], "loop": [],
            "head": [], "critic": [], "norms": [], "gates": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 1 and (
                name.endswith("alpha")
                or "forget_logit" in name
                or name.endswith("bias")
            ):
                buckets["gates"].append(p)
                continue
            if name.startswith("token_emb"):
                buckets["embed"].append(p)
            elif name.startswith("lm_head") or name.startswith("head_expand"):
                buckets["head"].append(p)
            elif name.startswith("critic"):
                buckets["critic"].append(p)
            elif name.startswith("final_norm"):
                buckets["norms"].append(p)
            elif name.startswith("loop_core"):
                buckets["loop" if p.ndim >= 2 else "norms"].append(p)
            elif name.startswith("base_blocks"):
                if p.ndim < 2:
                    buckets["norms"].append(p)
                elif ".mlp." in name:
                    buckets["mlp"].append(p)
                else:
                    buckets["ttt"].append(p)
            else:
                buckets["norms" if p.ndim < 2 else "mlp"].append(p)

        specs = [
            ("embed", base_lr * width_scale, 0.0),
            ("ttt", base_lr * width_scale, weight_decay),
            ("mlp", base_lr * width_scale, weight_decay),
            ("loop", base_lr * width_scale, weight_decay),
            ("head", base_lr * width_scale, weight_decay),
            ("critic", base_lr, weight_decay),
            ("norms", base_lr * 0.5, 0.0),
            ("gates", base_lr, 0.0),
        ]
        return [
            {"name": name, "params": buckets[name], "base_lr": lr, "weight_decay": wd}
            for name, lr, wd in specs
            if buckets[name]
        ]

    # ------------------------------------------------------------------
    # positional encoding
    # ------------------------------------------------------------------
    def _positional_encoding(self, length: int, offset: int, ref: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(offset, offset + length, device=ref.device, dtype=torch.float32)
        angles = pos[:, None] * self.pos_freq[None, :].to(ref.device)
        pe = ref.new_zeros((length, self.d_model), dtype=torch.float32)
        d = self.pos_dim
        pe[:, 0:d:2] = torch.sin(angles)
        pe[:, 1:d:2] = torch.cos(angles)
        return pe.to(dtype=ref.dtype)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        fast_state: Optional[Dict[str, torch.Tensor]] = None,
        position_offset: int = 0,
    ) -> ModelOutput:
        batch, seq_len = input_ids.shape
        x = self.token_emb(input_ids)
        x = x + self._positional_encoding(seq_len, position_offset, x)
        x = self.drop(x)

        state_in = fast_state or {}
        state_out: Dict[str, torch.Tensor] = {}
        fw_norm: List[torch.Tensor] = []
        fw_update: List[torch.Tensor] = []
        retrieval_alpha: List[torch.Tensor] = []
        for block in self.base_blocks:
            key = block.state_key
            x, block_state, block_metrics = block(x, state_in.get(key))
            state_out[key] = block_state
            fw_norm.append(block_metrics["fast_weight_norm"])
            fw_update.append(block_metrics["fast_update_norm"])
            if "retrieval_alpha" in block_metrics:
                retrieval_alpha.append(block_metrics["retrieval_alpha"])

        x, loop_metrics = self.loop_core(x, training=self.training)
        hidden = self.final_norm(x)
        logits = self.lm_head(hidden)
        if self.head_expand is not None:
            logits = logits + self.head_expand(hidden, self._expansion_start)

        lm_loss: Optional[torch.Tensor] = None
        critic_loss: Optional[torch.Tensor] = None
        loss: Optional[torch.Tensor] = None
        ponder_loss = loop_metrics["ponder_loss"]
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
            )
            with torch.no_grad():
                mask = targets.ne(-100)
                correct = (logits.detach().argmax(dim=-1) == targets).float()
                critic_logits = self.critic(hidden.detach())
            if mask.any():
                critic_loss = F.binary_cross_entropy_with_logits(
                    critic_logits[mask].float(), correct[mask].float()
                )
            else:
                critic_loss = logits.new_zeros(())
            loss = lm_loss
            loss = loss + self.cfg.ponder_weight * ponder_loss
            entropy_weight = float(getattr(self.cfg, "halt_entropy_weight", 0.0))
            if entropy_weight > 0:
                loss = loss - entropy_weight * loop_metrics.get(
                    "halt_entropy", logits.new_zeros(())
                )
            loss = loss + self.cfg.critic_weight * critic_loss

        if fw_norm:
            mean_fw_norm = torch.stack(fw_norm).mean()
            mean_fw_update = torch.stack(fw_update).mean()
        else:
            mean_fw_norm = logits.new_zeros(())
            mean_fw_update = logits.new_zeros(())
        mean_retrieval_alpha = (
            torch.stack(retrieval_alpha).mean() if retrieval_alpha else logits.new_zeros(())
        )

        metrics: Dict[str, object] = {
            "fast_weight_norm": mean_fw_norm.detach(),
            "fast_update_norm": mean_fw_update.detach(),
            "average_loop_steps": loop_metrics["average_loop_steps"],
            "loop_executed": loop_metrics["loop_executed"],
            "halt_probability": loop_metrics["halt_probability"],
            "halt_entropy": loop_metrics.get("halt_entropy", logits.new_zeros(())),
            "retrieval_alpha": mean_retrieval_alpha.detach(),
            "d_model": int(self.d_model),
            "num_layers": int(len(self.base_blocks)),
            "param_count": int(self.parameter_count()),
        }
        return ModelOutput(
            logits=logits,
            hidden=hidden,
            loss=loss,
            lm_loss=lm_loss,
            ponder_loss=ponder_loss,
            critic_loss=critic_loss,
            fast_state=state_out,
            metrics=metrics,
        )

    # ------------------------------------------------------------------
    # growth
    # ------------------------------------------------------------------
    def widen_model(self, new_dim: int) -> bool:
        """Function-preserving Net2Wider-style growth; returns success."""
        new_dim = int(new_dim)
        if new_dim <= self.d_model:
            return False
        if new_dim % 2 != 0:
            raise ValueError("new width must be even")
        opt = self._optimizer

        grow_embedding(self.token_emb, new_dim, optimizer=opt)
        for block in self.base_blocks:
            block.widen_dimensions(new_dim, optimizer=opt)
        self.loop_core.widen_dimensions(new_dim, optimizer=opt)
        self.final_norm.widen(new_dim, optimizer=opt)
        grow_linear(self.lm_head, new_in=new_dim, optimizer=opt, random_new_rows=False)

        wide_dim = new_dim - self._expansion_start
        if self.head_expand is None:
            self.head_expand = HeadExpansion(
                wide_dim, self.cfg.vocab_size, device=self.lm_head.weight.device
            )
        else:
            grow_linear(
                self.head_expand.proj,
                new_in=wide_dim,
                optimizer=opt,
                random_new_rows=False,
            )
        self.critic.widen_dimensions(new_dim, optimizer=opt)

        self.d_model = new_dim
        self._sync_optimizer()
        return True

    def add_layer(self) -> bool:
        """Append a zero-initialised TTT+MLP block before the looped core."""
        if len(self.base_blocks) >= self.pne.growth.max_layers:
            return False
        # New depth always enters at exactly zero so growth stays exact,
        # even when the initial blocks were seeded with alpha_init > 0.
        block = self._append_block(alpha_init=0.0)
        # The new block's retrieval residual is also a residual path; if it
        # were left at its initial value, add_layer() would change the logits.
        with torch.no_grad():
            block.ttt.retrieval_alpha.zero_()
        self._sync_optimizer()
        return True

    def freeze_block(self, block: TTTMLPBlock, dtype=None, offload: bool = False) -> None:
        block.freeze(dtype=dtype, offload=offload)
        self._sync_optimizer(drop=block.parameters())

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 48,
        temperature: float = 1.0,
        top_k: int = 0,
        fast_state: Optional[Dict[str, torch.Tensor]] = None,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[float]]:
        """Streaming autoregressive rollout (carries W_fast token by token)."""
        was_training = self.training
        self.eval()
        try:
            tokens = prompt_ids
            out = self.forward(tokens, fast_state=fast_state, position_offset=position_offset)
            mark_step(tokens.device)
            state = out.fast_state
            scores: List[float] = []
            next_pos = position_offset + tokens.shape[1]
            generated: List[torch.Tensor] = []
            for step in range(max_new_tokens):
                logits = out.logits[:, -1].float()
                score = torch.sigmoid(self.critic(out.hidden[:, -1])).mean().item()
                scores.append(float(score))
                if temperature <= 0:
                    nxt = logits.argmax(dim=-1)
                else:
                    scaled = logits / max(float(temperature), 1e-4)
                    if top_k and top_k > 0:
                        k = min(int(top_k), scaled.shape[-1])
                        values, _ = torch.topk(scaled, k, dim=-1)
                        cutoff = values[:, -1:].expand_as(scaled)
                        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                    probs = torch.softmax(scaled, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)
                generated.append(nxt)
                if step + 1 >= max_new_tokens:
                    break
                out = self.forward(nxt[:, None], fast_state=state, position_offset=next_pos)
                mark_step(tokens.device)
                state = out.fast_state
                next_pos += 1
            if generated:
                tokens = torch.cat([prompt_ids] + [g[:, None] for g in generated], dim=1)
            return tokens, scores
        finally:
            self.train(was_training)


__all__ = ["InfiniteAdaptiveLM", "ModelOutput", "PNEManager", "CriticHead", "HeadExpansion"]