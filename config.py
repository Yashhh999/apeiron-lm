"""Central configuration for the Self-Stabilizing Infinite Adaptive LM.

The design targets a single consumer GPU (8-16 GB) or one TPU v5e chip:

* ``ModelConfig``  -- initial dimensions, TTT / looped-core hyper-parameters.
* ``GrowthConfig`` -- progressive neural expansion (width + depth) triggers,
  VRAM budget and the freezing policy used by the PNE manager.
* ``TrainConfig``  -- the one-pass streaming recipe (optimiser, schedule, data,
  self-feedback controller and telemetry).

Everything is a plain dataclass so that a run can be reproduced from
``asdict(config)`` alone.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ModelConfig:
    """Static hyper-parameters of :class:`model.InfiniteAdaptiveLM`."""

    vocab_size: int = 256
    d_model: int = 256
    n_layers: int = 4
    mlp_ratio: float = 4.0
    seq_len: int = 256

    # --- TTT-Linear fast weights -------------------------------------
    # Tokens are processed in causal micro-chunks.  Outputs of a chunk are
    # computed *before* the chunk updates W_fast, which keeps the model
    # strictly causal while still allowing vectorised updates.
    ttt_chunk_size: int = 64
    inner_lr: float = 0.1
    # TTT-Linear inner objective.  False reproduces the original
    # implementation ("predict my own value"); True predicts the *next*
    # position's value, which is the next-token objective from the paper.
    ttt_next_target: bool = False
    forget_min: float = 0.98
    forget_max: float = 0.995

    # --- Causal retrieval branch (TTT + local attention) -------------
    # TTT fast weights are a linear associative memory with finite capacity:
    # exact retrieval of a byte string from ~40-250 positions back is hard
    # for a single W_fast.  A small causal, windowed content-attention branch
    # gives the block a direct read path while retaining TTT's unbounded
    # streaming state.  Set retrieval_window=0 to disable it.
    retrieval_window: int = 256
    retrieval_alpha_init: float = 0.1
    retrieval_head_dim: int = 64
    # L2-normalised q/k have dot products in [-1, 1]; without a temperature
    # the softmax is almost uniform and cannot copy a value. 4.0 gives sharp
    # but trainable attention on a 64-wide head.
    retrieval_scale_init: float = 4.0

    # --- Looped reasoning core (Adaptive Computation Time) -----------
    K_max: int = 3
    halt_threshold: float = 0.9
    adaptive_loop_train: bool = True
    ponder_weight: float = 0.01
    # A negative halt bias starts the loop above one step instead of at the
    # saddle point where the gate immediately collapses to step 1.
    halt_bias_init: float = -1.0
    loop_step_embed: bool = True
    loop_step_embed_init: float = 0.01
    loop_min_steps: int = 2
    # Entropy bonus on the Bernoulli halt gate (negative loss term).  This
    # counteracts the ponder cost's incentive to halt on the first step.
    halt_entropy_weight: float = 0.01

    # --- Regularisation / misc ---------------------------------------
    # Residual gates are zero-initialised in the paper recipe.  A small
    # non-zero value (e.g. 0.2) lets the branch contribute from step 0,
    # which is the A/B switch used to test the cold-start hypothesis.
    alpha_init: float = 0.0
    dropout: float = 0.0
    pos_encoding_dim: int = 64
    critic_weight: float = 0.1
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.d_model < 8:
            raise ValueError("d_model must be >= 8")
        if self.d_model % 2 != 0:
            raise ValueError("d_model must be even (sinusoidal positions)")
        if not 0.0 < self.forget_min <= self.forget_max < 1.0:
            raise ValueError("forget gates must satisfy 0 < min <= max < 1")
        if self.K_max < 1:
            raise ValueError("K_max must be >= 1")
        if self.ttt_chunk_size < 1:
            raise ValueError("ttt_chunk_size must be >= 1")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if self.retrieval_window < 0:
            raise ValueError("retrieval_window must be >= 0 (0 disables retrieval)")
        if self.retrieval_head_dim < 8:
            raise ValueError("retrieval_head_dim must be >= 8")
        if self.retrieval_scale_init <= 0:
            raise ValueError("retrieval_scale_init must be positive")
        if not 1 <= self.loop_min_steps <= self.K_max:
            raise ValueError("loop_min_steps must be in [1, K_max]")
        if self.halt_entropy_weight < 0:
            raise ValueError("halt_entropy_weight must be non-negative")
        # The positional encoding is frozen at its creation width so that
        # widening the residual stream never changes the old coordinates.
        self.pos_encoding_dim = min(int(self.pos_encoding_dim), int(self.d_model))
        if self.pos_encoding_dim % 2:
            self.pos_encoding_dim -= 1
        self.pos_encoding_dim = max(2, self.pos_encoding_dim)

    @property
    def mlp_hidden(self) -> int:
        return max(8, int(round(self.mlp_ratio * self.d_model)))


@dataclass
class GrowthConfig:
    """Progressive Neural Expansion (PNE) and memory policy."""

    width_plan: Tuple[int, ...] = (256, 384, 512, 768)
    max_layers: int = 8

    # Loss-plateau detector (operates on an EMA of the streaming loss).
    plateau_window: int = 200
    plateau_tol: float = 2e-3
    # "Surprise": mean Frobenius norm of the fast-weight update, normalised
    # by sqrt(D).  High surprise while loss is flat == representational
    # bottleneck, exactly the signal PNE should react to.
    surprise_threshold: float = 0.01
    min_steps_before_growth: int = 300
    growth_cooldown: int = 200
    # "alternate" | "width_first" | "depth_first"
    growth_mode: str = "alternate"

    # --- VRAM watchdog -----------------------------------------------
    vram_budget_gb: float = 8.0
    vram_freeze_fraction: float = 0.75
    # "float16" | "bfloat16" | "none"
    freeze_dtype: str = "float16"
    offload_frozen: bool = False
    max_frozen_layers: int = 4

    def __post_init__(self) -> None:
        plan = tuple(int(w) for w in self.width_plan)
        if not plan:
            raise ValueError("width_plan must not be empty")
        if list(plan) != sorted(set(plan)):
            raise ValueError("width_plan must be strictly increasing")
        if any(w % 2 for w in plan):
            raise ValueError("width_plan entries must be even")
        self.width_plan = plan
        if self.max_layers < 1:
            raise ValueError("max_layers must be >= 1")
        if not 0.0 < self.vram_freeze_fraction <= 1.0:
            raise ValueError("vram_freeze_fraction must be in (0, 1]")
        if self.growth_mode not in ("alternate", "width_first", "depth_first"):
            raise ValueError(f"unknown growth_mode {self.growth_mode!r}")

    def next_width(self, current: int) -> Optional[int]:
        """First planned width strictly larger than ``current``."""
        for width in self.width_plan:
            if width > current:
                return int(width)
        return None


@dataclass
class TrainConfig:
    """One-pass streaming training recipe."""

    # --- optimiser ---------------------------------------------------
    lr: float = 3e-4
    mup_ref_width: int = 0  # 0 -> use the initial model width
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0

    # --- schedule ----------------------------------------------------
    warmup_steps: int = 100
    min_lr_ratio: float = 0.05

    # --- streaming ---------------------------------------------------
    batch_size: int = 2
    seq_len: int = 256
    max_steps: int = 2000
    state_reset_every: int = 0

    # --- data --------------------------------------------------------
    dataset: str = "synthetic"  # "synthetic" | "memory" | "hf"
    hf_dataset: Optional[str] = None
    hf_config: Optional[str] = None
    hf_split: str = "train"
    hf_text_column: str = "text"
    strict_data: bool = False
    hf_tokenizer: Optional[str] = None
    # In-context copy task (``dataset='memory'``): distance between the
    # source value and the query, and the number of bytes to copy.
    memory_fill: int = 32
    memory_answer_len: int = 8

    # --- telemetry / IO ----------------------------------------------
    device: str = "auto"
    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    log_every: int = 10
    save_every: int = 500
    # 0 disables the corresponding stop condition.  These are deliberately
    # checked in the inner loop so a rented GPU cannot silently overrun.
    max_hours: float = 0.0
    max_tokens: int = 0
    hourly_rate: float = 0.0
    keep_checkpoints: int = 0
    out_dir: str = "runs"
    tensorboard: bool = True
    seed: int = 1337

    # --- self-feedback controller ------------------------------------
    self_feedback_every: int = 250
    self_feedback_max_new: int = 48
    critic_threshold: float = 0.9
    self_feedback_weight: float = 0.25
    self_feedback_temperature: float = 0.8

    # --- memory / growth cadence -------------------------------------
    vram_check_every: int = 20

    model: ModelConfig = field(default_factory=ModelConfig)
    growth: GrowthConfig = field(default_factory=GrowthConfig)

    def __post_init__(self) -> None:
        if self.mup_ref_width <= 0:
            self.mup_ref_width = self.model.d_model
        if self.batch_size < 1 or self.seq_len < 2:
            raise ValueError("batch_size must be >= 1 and seq_len >= 2")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_hours < 0 or self.max_tokens < 0 or self.hourly_rate < 0:
            raise ValueError("max_hours, max_tokens and hourly_rate must be non-negative")
        if self.keep_checkpoints < 0:
            raise ValueError("keep_checkpoints must be non-negative")
        if self.dataset not in ("synthetic", "memory", "hf"):
            raise ValueError("dataset must be 'synthetic', 'memory' or 'hf'")
        if self.dataset == "hf" and not self.hf_dataset:
            raise ValueError("dataset='hf' requires hf_dataset")
        if self.model.seq_len < self.seq_len:
            # The model itself is agnostic to sequence length; keep the
            # configured training length as the canonical value.
            self.model.seq_len = self.seq_len

    def to_dict(self) -> Dict:
        return asdict(self)


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``auto`` to TPU/XLA, CUDA, or CPU.

    Importing :mod:`torch_xla` registers the ``xla`` device type.  It is
    optional so the GPU/CPU path keeps working without PyTorch/XLA installed.
    """
    import torch

    if requested in ("tpu", "xla"):
        requested = "xla"
    if requested == "auto":
        try:
            import torch_xla  # noqa: F401
            import torch_xla.core.xla_model as xm

            # Force PJRT initialization so a machine with the package installed
            # but no TPU does not silently resolve to a broken xla device.
            xm.xla_device()
            return "xla"
        except Exception:
            return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "xla":
        try:
            import torch_xla  # noqa: F401
            import torch_xla.core.xla_model as xm

            xm.xla_device()
        except Exception as exc:
            raise RuntimeError(
                "XLA device requested but torch_xla/PJRT is unavailable: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def default_config() -> TrainConfig:
    """A sane 8 GB recipe with byte-level vocabulary."""
    return TrainConfig()


__all__ = ["ModelConfig", "GrowthConfig", "TrainConfig", "resolve_device", "default_config"]