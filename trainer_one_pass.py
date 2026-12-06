"""Single-pass, streaming trainer for :class:`model.InfiniteAdaptiveLM`.

There is no epoch loop.  A never-ending ``IterableDataset`` feeds causally
contiguous windows; ``W_fast`` is carried (detached) from batch to batch so
the model keeps learning at test time over an unbounded horizon.

During the pass the trainer:

* logs CE / ponder / critic / fast-weight telemetry,
* triggers PNE growth on a loss plateau accompanied by a high fast-weight
  update signal, with a cooldown and an LR warm restart,
* calls the VRAM watchdog which freezes (and optionally compresses/offloads)
  the oldest layers,
* periodically samples its own rollouts, verifies them syntactically, scores
  them with the critic and only then performs a gated self-distillation step.

Run it with ``python trainer_one_pass.py --steps 2000``.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import signal
import time
from collections import deque
from typing import Deque, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from accelerator import (
    autocast_context,
    empty_cache,
    is_xla,
    mark_step,
    to_cpu_tree,
    to_device_tree,
)
from config import GrowthConfig, ModelConfig, TrainConfig, resolve_device
from layers.norms_and_mup import DynamicAdamW
from model import InfiniteAdaptiveLM


# ---------------------------------------------------------------------------
# Dataset streams
# ---------------------------------------------------------------------------

class SyntheticLogicStream(IterableDataset):
    """Endless byte-level stream of small programs and arithmetic traces.

    Windows are *contiguous* (stride ``seq_len``), so consecutive batches form
    one long document instead of i.i.d. snippets.  That matters for TTT: the
    fast weights are supposed to accumulate memory across the stream.
    """

    def __init__(self, seq_len: int, seed: int = 0) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.seed = int(seed)

    def _make_chunk(self, rng: random.Random) -> bytes:
        lines: List[str] = []
        for _ in range(rng.randint(14, 26)):
            a = rng.randint(0, 99)
            b = rng.randint(0, 99)
            n = rng.randint(1, 9)
            kind = rng.randrange(4)
            if kind == 0:
                lines += [
                    f"a = {a}",
                    f"b = {b}",
                    f"c = a + b  # {a + b}",
                    "print(c)",
                    "",
                ]
            elif kind == 1:
                lines += [
                    "def f(x):",
                    f"    if x > {a}:",
                    f"        return x - {a}",
                    f"    return x + {b}",
                    "",
                ]
            elif kind == 2:
                lines += [
                    "total = 0",
                    f"for i in range({n}):",
                    f"    total += i * {b}",
                    "print(total)",
                    "",
                ]
            else:
                lines += [
                    f"# step {a}",
                    f"x = {b}",
                    f"x = x * {n} + {a}",
                    f"assert x >= {a}",
                    "",
                ]
        return ("\n".join(lines) + "\n").encode("utf-8")

    def __iter__(self) -> Iterator[torch.Tensor]:
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        rng = random.Random(self.seed + 131 * worker)
        window = self.seq_len + 1
        buffer = bytearray()
        pos = 0
        while True:
            while len(buffer) - pos < window:
                if pos:
                    buffer = buffer[pos:]
                    pos = 0
                buffer.extend(self._make_chunk(rng))
            data = buffer[pos : pos + window]
            pos += self.seq_len
            yield torch.tensor(list(data), dtype=torch.long)


class MemoryTaskStream(IterableDataset):
    """In-context copy task: recover a value from ~40 bytes earlier.

    Each window is one record::

        = ---- ... ---- !VALUE ---- ... ---- ?VALUE

    The value appears exactly twice: once as the source and once as the
    answer, separated by filler.  Filler is deterministic (``-``), so the
    only unpredictable bytes are the answer itself - the cross-entropy is
    therefore a direct measure of how well the model can *retrieve* a byte
    string from its own context.  A bigram or any recency-only model scores
    ``log(26) = 3.26`` nats on the answer; a model that copies scores ~0.

    ``fill_len`` controls the distance: values above ``seq_len`` place the
    source outside a single attention window, leaving only a persistent
    state (``W_fast``) able to carry it across.
    """

    ALPHABET = b"abcdefghijklmnopqrstuvwxyz"

    def __init__(self, seq_len: int, seed: int = 0, fill_len: int = 32,
                 answer_len: int = 8) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.answer_len = max(1, min(int(answer_len), self.seq_len // 8))
        budget = self.seq_len - 7 - 2 * self.answer_len
        if budget < 2:
            raise ValueError("seq_len too small for the memory task")
        half = max(1, min(int(fill_len), budget // 2))
        self.fill_a = half
        self.fill_b = budget - half
        self.answer_start = 7 + self.fill_a + self.answer_len + self.fill_b
        self.record_len = self.answer_start + self.answer_len
        assert self.record_len == self.seq_len

    def answer_positions(self, length: Optional[int] = None) -> List[int]:
        """Input positions whose target byte is part of the answer."""
        length = self.seq_len if length is None else int(length)
        return [p for p in range(self.answer_start - 1, self.answer_start + self.answer_len - 1) if p < length]

    def _make_record(self, rng: random.Random) -> bytes:
        value = bytes(rng.choice(self.ALPHABET) for _ in range(self.answer_len))
        fill_a = b"-" * self.fill_a
        fill_b = b"-" * self.fill_b
        return b"= " + fill_a + b" !" + value + b" " + fill_b + b" ?" + value

    def __iter__(self) -> Iterator[torch.Tensor]:
        info = torch.utils.data.get_worker_info()
        worker = info.id if info is not None else 0
        rng = random.Random(self.seed + 7919 * worker)
        while True:
            record = self._make_record(rng)
            window = record + b"\n"
            yield torch.tensor(list(window), dtype=torch.long)

class HFStreamingTextStream(IterableDataset):
    """HuggingFace ``datasets`` streaming text, byte-tokenised.

    Missing dependency / offline / gated dataset never breaks a run: the
    stream degrades to :class:`SyntheticLogicStream` and prints a warning.
    """

    def __init__(self, seq_len: int, dataset: str, config: Optional[str] = None,
                 split: str = "train", text_column: str = "text", seed: int = 0,
                 strict: bool = False) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.dataset_name = dataset
        self.config_name = config
        self.split = split
        self.text_column = text_column
        self.seed = int(seed)
        self.strict = bool(strict)

    def _rows(self) -> Iterator[Dict]:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(
            self.dataset_name,
            self.config_name,
            split=self.split,
            streaming=True,
        )
        while True:
            produced = False
            for row in ds:
                produced = True
                yield row
            if not produced:
                return

    def __iter__(self) -> Iterator[torch.Tensor]:
        window = self.seq_len + 1
        try:
            rows = self._rows()
            first = next(rows)
        except Exception as exc:  # offline, missing package, gated dataset, ...
            if self.strict:
                raise RuntimeError(
                    f"strict_data: HuggingFace stream unavailable ({type(exc).__name__}: {exc})"
                ) from exc
            print(f"[data] HuggingFace streaming unavailable ({type(exc).__name__}: {exc}); "
                  "falling back to the synthetic stream.")
            yield from SyntheticLogicStream(self.seq_len, self.seed).__iter__()
            return

        buffer = bytearray()
        pos = 0
        pending = [first]
        while True:
            while len(buffer) - pos < window:
                if pos:
                    buffer = buffer[pos:]
                    pos = 0
                try:
                    row = pending.pop(0) if pending else next(rows)
                except StopIteration:
                    break
                except Exception as exc:
                    if self.strict:
                        raise RuntimeError(
                            f"strict_data: HuggingFace stream interrupted "
                            f"({type(exc).__name__}: {exc})"
                        ) from exc
                    print(f"[data] HuggingFace stream interrupted ({type(exc).__name__}: {exc}); "
                          "continuing with the synthetic stream.")
                    yield from SyntheticLogicStream(self.seq_len, self.seed).__iter__()
                    return
                text = row.get(self.text_column, "")
                if not isinstance(text, str):
                    text = str(text)
                buffer.extend((text + "\n\n").encode("utf-8", errors="replace")[:65536])
            if len(buffer) < window:
                return
            data = buffer[pos : pos + window]
            pos += self.seq_len
            yield torch.tensor(list(data), dtype=torch.long)


def build_stream(cfg: TrainConfig) -> IterableDataset:
    if cfg.dataset == "memory":
        return MemoryTaskStream(
            cfg.seq_len,
            cfg.seed,
            fill_len=cfg.memory_fill,
            answer_len=cfg.memory_answer_len,
        )
    if cfg.dataset == "hf" and cfg.hf_dataset:
        return HFStreamingTextStream(
            cfg.seq_len,
            cfg.hf_dataset,
            config=cfg.hf_config,
            split=cfg.hf_split,
            text_column=cfg.hf_text_column,
            seed=cfg.seed,
            strict=cfg.strict_data,
        )
    return SyntheticLogicStream(cfg.seq_len, cfg.seed)


# ---------------------------------------------------------------------------
# Syntax / quality verifier for self-generated rollouts
# ---------------------------------------------------------------------------

def verify_trajectory(tokens: Sequence[int]) -> Tuple[bool, str]:
    """Cheap deterministic checks a rollout must pass before self-training."""
    data = bytes(int(t) & 0xFF for t in tokens)
    if len(data) < 8:
        return False, "too-short"
    printable = sum(1 for b in data if 32 <= b < 127 or b in (9, 10, 13))
    if printable / len(data) < 0.92:
        return False, "non-printable"
    text = data.decode("utf-8", errors="ignore")
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: List[str] = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack.pop() != pairs[ch]:
                return False, "brackets"
    if stack:
        return False, "unclosed-brackets"
    toks = text.split()
    if len(toks) >= 8:
        trigrams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
        if len(set(trigrams)) / len(trigrams) < 0.6:
            return False, "repetition"
    return True, "ok"


# ---------------------------------------------------------------------------
# Learning-rate schedule: warmup + cosine cycles + explicit warm restarts
# ---------------------------------------------------------------------------

class CosineRestartScheduler:
    """A common multiplier applied to every muP-scaled AdamW group."""

    def __init__(
        self,
        optimizer: DynamicAdamW,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.05,
        cycle_steps: Optional[int] = None,
    ) -> None:
        self.optimizer = optimizer
        self.base_warmup = max(1, int(warmup_steps))
        self.warmup = self.base_warmup
        self.total_steps = max(1, int(total_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        self._cycle_t = 0
        self._cycle_len = int(cycle_steps or max(100, self.total_steps))
        self.steps = 0
        self.last_factor = 1.0
        self.restarts = 0
        self.apply()

    def factor_at(self, t: int) -> float:
        warm = min(1.0, float(t + 1) / float(max(1, self.warmup)))
        progress = min(1.0, float(t) / float(max(1, self._cycle_len)))
        cosine = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )
        return float(warm * cosine)

    def apply(self) -> None:
        self.last_factor = self.factor_at(self._cycle_t)
        self.optimizer.apply_lr_factor(self.last_factor)

    def step(self) -> None:
        self._cycle_t += 1
        self.steps += 1
        if self._cycle_t >= self._cycle_len and self._cycle_t < self.total_steps:
            self._cycle_t = 0
            self._cycle_len = min(self.total_steps, self._cycle_len * 2)
        self.apply()

    def restart(self, warmup_steps: Optional[int] = None) -> None:
        """Warm restart after a PNE event: jump back to the top of the cycle."""
        self._cycle_t = 0
        self.warmup = max(1, int(warmup_steps)) if warmup_steps is not None else min(20, self.base_warmup)
        self.restarts += 1
        self.apply()


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class OnePassTrainer:
    """Streaming trainer with PNE growth, VRAM control and self-feedback."""

    def __init__(
        self,
        cfg: TrainConfig,
        model: Optional[InfiniteAdaptiveLM] = None,
        resume_path: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(resolve_device(cfg.device))
        self._seed_everything(cfg.seed)
        self.vocab = int(cfg.model.vocab_size)
        self.model = model if model is not None else InfiniteAdaptiveLM(cfg.model, cfg.growth)
        self.model.to(self.device)
        self.optimizer = DynamicAdamW(
            self.model,
            base_lr=cfg.lr,
            ref_width=cfg.mup_ref_width,
            weight_decay=cfg.weight_decay,
            betas=cfg.betas,
            eps=cfg.eps,
        )
        self.model.attach_optimizer(self.optimizer)
        self.scheduler = CosineRestartScheduler(
            self.optimizer,
            warmup_steps=cfg.warmup_steps,
            total_steps=cfg.max_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )

        self.amp_dtype = self._resolve_amp_dtype(cfg.amp_dtype)
        self.use_amp = bool(cfg.use_amp) and self.device.type in ("cuda", "xla")
        if self.device.type == "xla" and self.amp_dtype == torch.float16:
            # TPU v5e has native bfloat16 but no practical fp16 GEMM path.
            print("[amp] TPU/XLA selected: forcing bfloat16 instead of float16")
            self.amp_dtype = torch.bfloat16
        self.scaler = None
        if self.use_amp and self.amp_dtype == torch.float16 and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        self.loader = DataLoader(
            build_stream(cfg),
            batch_size=cfg.batch_size,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            drop_last=True,
        )
        self._loader_iter = iter(self.loader)
        self._fast_state: Optional[Dict[str, torch.Tensor]] = None
        self._token_offset = 0

        self.step = 0
        self.tokens_seen = 0
        self._token_offset = 0
        self.last_growth_step = -10 ** 9
        self._stop_requested = False
        self._skipped_steps = 0
        self._session_start = time.time()
        self._session_start_tokens = 0
        self._resume_path = resume_path
        self.loss_window: Deque[float] = deque(maxlen=max(2, cfg.growth.plateau_window))
        self.surprise_ema = 0.0
        self.growth_events: List[Dict] = []
        self.feedback_events: List[Dict] = []
        self.telemetry: List[Dict] = []

        os.makedirs(cfg.out_dir, exist_ok=True)
        self.metrics_path = os.path.join(cfg.out_dir, "metrics.jsonl")
        with open(self.metrics_path, "a" if resume_path else "w", encoding="utf-8") as fh:
            fh.write("")
        self.writer = None
        if cfg.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore

                self.writer = SummaryWriter(log_dir=os.path.join(cfg.out_dir, "tb"))
            except Exception as exc:
                print(f"[tb] tensorboard unavailable ({type(exc).__name__}); continuing without it.")

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        with open(os.path.join(cfg.out_dir, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(cfg.to_dict(), fh, indent=2)
        print(
            f"[init] device={self.device} params={self.model.parameter_count():,} "
            f"d_model={self.model.d_model} layers={len(self.model.base_blocks)} "
            f"vocab={self.vocab} amp={self.use_amp}/{self.amp_dtype}"
        )
        if resume_path:
            self._load_resume(resume_path)

    def _load_resume(self, path: str) -> None:
        """Restore model/optimizer/stream state and fast-forward the stream."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"resume checkpoint not found: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for event in ckpt.get("growth_events", []):
            action = event.get("action")
            new = event.get("new", {})
            if action == "width":
                target = int(new.get("d_model", self.model.d_model))
                if target > self.model.d_model:
                    self.model.widen_model(target)
            elif action == "depth":
                target_layers = int(new.get("n_layers", len(self.model.base_blocks)))
                while len(self.model.base_blocks) < target_layers:
                    if not self.model.add_layer():
                        break
        self.model.load_state_dict(ckpt["model"])
        try:
            opt_state = to_device_tree(ckpt["optimizer"], self.device)
            self.optimizer.load_state_dict(opt_state)
        except Exception as exc:
            print(f"[resume] optimizer state skipped ({type(exc).__name__}: {exc})")
        self.step = int(ckpt.get("step", 0))
        self.tokens_seen = int(ckpt.get("tokens_seen", 0))
        self._token_offset = int(ckpt.get("token_offset", 0))
        self.last_growth_step = int(ckpt.get("last_growth_step", -10 ** 9))
        self.growth_events = list(ckpt.get("growth_events", []))
        self.feedback_events = list(ckpt.get("feedback_events", []))
        saved_sched = ckpt.get("scheduler")
        if saved_sched:
            for key, value in saved_sched.items():
                if hasattr(self.scheduler, key):
                    setattr(self.scheduler, key, value)
            self.scheduler.apply()
        fs = ckpt.get("fast_state")
        if fs:
            self._fast_state = {
                k: v.detach().to(self.device) for k, v in fs.items()
            }
        self._session_start = time.time()
        self._session_start_tokens = self.tokens_seen
        if self.cfg.dataset in ("synthetic", "memory"):
            skip = min(self.step, 100_000)
            for _ in range(skip):
                try:
                    next(self._loader_iter)
                except StopIteration:
                    self._loader_iter = iter(self.loader)
                    next(self._loader_iter)
            print(f"[resume] fast-forwarded {skip} batches of {self.cfg.dataset} data")
        elif self.cfg.dataset == "hf":
            print("[resume] HF streaming cannot cheaply skip; data restarts at the beginning")
        print(
            f"[resume] {path} -> step {self.step}, tokens {self.tokens_seen:,}, "
            f"d_model {self.model.d_model}, layers {len(self.model.base_blocks)}"
        )

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            import torch_xla.core.xla_model as xm

            xm.set_rng_state(seed)
        except Exception:
            pass

    @staticmethod
    def _resolve_amp_dtype(name: str) -> torch.dtype:
        return {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
        }.get(str(name).lower(), torch.bfloat16)

    # -- helpers -------------------------------------------------------
    def _autocast(self):
        return autocast_context(self.device, self.amp_dtype, self.use_amp)

    def _next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        for _ in range(16):
            try:
                batch = next(self._loader_iter)
            except StopIteration:
                self._loader_iter = iter(self.loader)
                continue
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            batch = batch.to(self.device, non_blocking=(self.device.type == "cuda")).long()
            if batch.shape[1] < 2:
                continue
            batch = batch % self.vocab
            return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
        raise RuntimeError("data stream produced no usable batch")

    def _maybe_reset_state(self) -> None:
        every = int(self.cfg.state_reset_every)
        if every > 0 and self.step > 0 and self.step % every == 0:
            self._fast_state = None
            self._token_offset = 0

    def _plateau(self) -> bool:
        window = max(2, int(self.cfg.growth.plateau_window))
        if len(self.loss_window) < window:
            return False
        values = list(self.loss_window)[-window:]
        half = window // 2
        first = sum(values[:half]) / half
        second = sum(values[half:]) / (window - half)
        return abs(first - second) <= float(self.cfg.growth.plateau_tol) * max(1.0, abs(second))

    def _sync_growth_metrics(self, out) -> None:
        update = float(out.metrics["fast_update_norm"].detach().cpu())
        self.surprise_ema = 0.9 * self.surprise_ema + 0.1 * update

    def _maybe_grow(self) -> None:
        growth = self.cfg.growth
        if self.step < growth.min_steps_before_growth:
            return
        if self.step - self.last_growth_step < growth.growth_cooldown:
            return
        if not self.model.pne.can_grow():
            return
        if not self._plateau():
            return
        if self.surprise_ema < growth.surprise_threshold:
            return
        self.model.pne.steps = self.step
        event = self.model.pne.grow()
        if event is None:
            return
        self.last_growth_step = self.step
        self.loss_window.clear()
        self.scheduler.restart(warmup_steps=min(20, max(1, self.cfg.warmup_steps)))
        self.growth_events.append(event)
        print(
            f"[pne] step {self.step}: {event['action']} -> "
            f"d_model={event['new']['d_model']} layers={event['new']['n_layers']} "
            f"params={event['params']:,} (lr restarted)"
        )
        empty_cache(self.device)

    def _maybe_watch_vram(self) -> None:
        if self.device.type not in ("cuda", "xla"):
            return
        if self.step % max(1, int(self.cfg.vram_check_every)) != 0:
            return
        actions = self.model.pne.enforce_vram_budget()
        if actions:
            stats = self.model.pne.vram_stats()
            print(
                f"[vram] step {self.step}: {actions} "
                f"alloc={stats['allocated_gb']:.2f}GB/{stats['budget_gb']:.2f}GB"
            )

    # -- self-feedback ------------------------------------------------
    def _self_feedback(self) -> None:
        cfg = self.cfg
        prompts = [b"\ndef ", b"\nfor i in range(", b"\na = ", b"\nif x > ", b"# step "]
        prompt = prompts[self.step % len(prompts)]
        prompt_ids = torch.tensor(
            [b % self.vocab for b in prompt], dtype=torch.long, device=self.device
        )[None]
        was_training = self.model.training
        self.model.eval()
        try:
            tokens, scores = self.model.generate(
                prompt_ids,
                max_new_tokens=max(1, int(cfg.self_feedback_max_new)),
                temperature=cfg.self_feedback_temperature,
                top_k=40,
                fast_state=self._fast_state,
                position_offset=self._token_offset,
            )
        finally:
            self.model.train(was_training)

        generated = tokens[0, prompt_ids.shape[1] :].tolist()
        valid, reason = verify_trajectory(generated)
        critic_score = float(sum(scores) / max(1, len(scores))) if scores else 0.0
        accepted = bool(valid and critic_score >= float(cfg.critic_threshold))
        record = {
            "step": int(self.step),
            "critic_score": critic_score,
            "valid": bool(valid),
            "reason": reason,
            "accepted": accepted,
            "generated": len(generated),
        }
        self.feedback_events.append(record)
        print(
            f"[self-feedback] step {self.step}: score={critic_score:.3f} "
            f"valid={valid} ({reason}) accepted={accepted}"
        )
        if not accepted or len(generated) < 8:
            return

        seq = tokens[0].detach()[: prompt_ids.shape[1] + len(generated)]
        inputs = seq[:-1][None]
        targets = seq[1:][None].clone()
        prompt_len = max(0, prompt_ids.shape[1] - 1)
        if prompt_len > 0:
            targets[:, :prompt_len] = -100
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        out = None
        try:
            with self._autocast():
                out = self.model(inputs, targets=targets)
            if out.lm_loss is None or not torch.isfinite(out.lm_loss):
                return
            loss = out.lm_loss * float(cfg.self_feedback_weight)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.trainable_parameters(), cfg.grad_clip)
                self.scaler.step(self.optimizer.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.trainable_parameters(), cfg.grad_clip)
                self.optimizer.step()
            mark_step(self.device)
            self.scheduler.step()
            record["trained"] = True
        except Exception as exc:
            record["trained"] = False
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[self-feedback] skipped update: {record['error']}")
        finally:
            self.optimizer.zero_grad(set_to_none=True)

    # -- telemetry / checkpoints --------------------------------------
    def _record(self, out, loss_value: float, grad_norm: float) -> Dict:
        def scalar(value) -> float:
            if torch.is_tensor(value):
                return float(value.detach().float().cpu())
            return float(value)

        stats = self.model.pne.vram_stats()
        elapsed = max(1e-9, time.time() - self._session_start)
        session_tokens = max(0, int(self.tokens_seen) - int(self._session_start_tokens))
        tokens_per_sec = float(session_tokens / elapsed)
        est_cost = float(elapsed / 3600.0 * float(self.cfg.hourly_rate))
        record = {
            "step": int(self.step),
            "loss": float(loss_value),
            "loss_ema": float(sum(self.loss_window) / max(1, len(self.loss_window))),
            "lm_loss": scalar(out.lm_loss) if out.lm_loss is not None else None,
            "ponder_loss": scalar(out.ponder_loss),
            "critic_loss": scalar(out.critic_loss) if out.critic_loss is not None else None,
            "param_count": int(self.model.parameter_count()),
            "trainable_params": int(self.model.trainable_parameter_count()),
            "current_dim": int(self.model.d_model),
            "num_layers": int(len(self.model.base_blocks)),
            "avg_loop_steps": scalar(out.metrics["average_loop_steps"]),
            "loop_executed": scalar(out.metrics["loop_executed"]),
            "halt_probability": scalar(out.metrics["halt_probability"]),
            "fast_weight_norm": scalar(out.metrics["fast_weight_norm"]),
            "fast_update_norm": scalar(out.metrics["fast_update_norm"]),
            "surprise_ema": float(self.surprise_ema),
            "grad_norm": float(grad_norm),
            "lr_factor": float(self.scheduler.last_factor),
            "vram_gb": float(stats["allocated_gb"]),
            "vram_fraction": float(stats["fraction"]),
            "tokens_seen": int(self.tokens_seen),
            "session_tokens": int(session_tokens),
            "tokens_per_sec": tokens_per_sec,
            "session_elapsed_sec": float(elapsed),
            "est_cost_usd": est_cost,
            "halt_entropy": scalar(out.metrics.get("halt_entropy", 0.0)),
            "retrieval_alpha": scalar(out.metrics.get("retrieval_alpha", 0.0)),
            "growth_events": len(self.growth_events),
            "accepted_self_feedback": sum(1 for e in self.feedback_events if e["accepted"]),
            "wall_time": time.time(),
        }
        return record

    def _log(self, record: Dict) -> None:
        self.telemetry.append(record)
        with open(self.metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        print(
            f"step {record['step']:5d} | loss {record['loss']:.4f} "
            f"| lm {record['lm_loss']:.4f} | pond {record['ponder_loss']:.4f} "
            f"| dim {record['current_dim']} L {record['num_layers']} "
            f"| loops {record['avg_loop_steps']:.2f}/{record['loop_executed']} "
            f"| |Wf| {record['fast_weight_norm']:.3f} "
            f"| gn {record['grad_norm']:.2f} | lr {record['lr_factor']:.3f} "
            f"| {record['tokens_per_sec']/1000:.2f}k tok/s "
            f"| ${record['est_cost_usd']:.2f} | vram {record['vram_gb']:.2f}GB"
        )
        if self.writer is not None:
            for key in (
                "loss", "lm_loss", "ponder_loss", "critic_loss", "param_count",
                "current_dim", "num_layers", "avg_loop_steps", "fast_weight_norm",
                "fast_update_norm", "grad_norm", "lr_factor", "vram_gb",
                "accepted_self_feedback",
            ):
                value = record.get(key)
                if value is not None:
                    self.writer.add_scalar(key, value, record["step"])

    def _save(self, name: str) -> str:
        path = os.path.join(self.cfg.out_dir, name)
        payload = {
            # XLA tensors cannot be pickled by torch.save; the recursive
            # conversion is a no-op for CUDA/CPU runs.
            "model": to_cpu_tree(self.model.state_dict()),
            "optimizer": to_cpu_tree(self.optimizer.state_dict()),
            "step": int(self.step),
            "tokens_seen": int(self.tokens_seen),
            "token_offset": int(self._token_offset),
            "last_growth_step": int(self.last_growth_step),
            "config": self.cfg.to_dict(),
            "growth_events": self.growth_events,
            "feedback_events": self.feedback_events,
            "scheduler": {
                "warmup": int(self.scheduler.warmup),
                "base_warmup": int(self.scheduler.base_warmup),
                "total_steps": int(self.scheduler.total_steps),
                "min_lr_ratio": float(self.scheduler.min_lr_ratio),
                "_cycle_t": int(self.scheduler._cycle_t),
                "_cycle_len": int(self.scheduler._cycle_len),
                "steps": int(self.scheduler.steps),
                "last_factor": float(self.scheduler.last_factor),
                "restarts": int(self.scheduler.restarts),
            },
            "fast_state": (
                {k: v.detach().cpu() for k, v in self._fast_state.items()}
                if self._fast_state
                else None
            ),
        }
        torch.save(payload, path)
        torch.save(payload, os.path.join(self.cfg.out_dir, "checkpoint.pt"))
        self._prune_checkpoints(keep=int(self.cfg.keep_checkpoints))
        return path

    def _prune_checkpoints(self, keep: int) -> None:
        if keep <= 0:
            return
        files = sorted(
            glob.glob(os.path.join(self.cfg.out_dir, "checkpoint_step_*.pt")),
            key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]),
        )
        for old in files[:-keep]:
            try:
                os.remove(old)
            except OSError:
                pass

    def _handle_stop_signal(self, signum, frame) -> None:  # noqa: ARG002
        self._stop_requested = True
        print(f"[stop] signal {signum} received; will save after the current step.")

    def _stop_reason(self, elapsed: float) -> Optional[str]:
        if self._stop_requested:
            return "signal"
        if self.cfg.max_hours > 0 and elapsed >= float(self.cfg.max_hours) * 3600.0:
            return "max_hours"
        if self.cfg.max_tokens > 0 and self.tokens_seen >= int(self.cfg.max_tokens):
            return "max_tokens"
        return None

    # -- main loop ----------------------------------------------------
    def train(self, max_steps: Optional[int] = None) -> List[Dict]:
        cfg = self.cfg
        limit = int(max_steps if max_steps is not None else cfg.max_steps)
        self.model.train()
        start = time.time()
        old_handlers = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                old_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_stop_signal)
            except (ValueError, OSError):
                pass
        stop_reason: Optional[str] = None
        print(f"[train] starting one-pass stream for {limit} steps (no epochs).")

        while self.step < limit:
            stop_reason = self._stop_reason(time.time() - start)
            if stop_reason is not None:
                print(f"[stop] {stop_reason} reached at step {self.step}; saving.")
                break
            self._maybe_reset_state()
            input_ids, targets = self._next_batch()
            self.tokens_seen += int(input_ids.numel())

            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                out = self.model(
                    input_ids,
                    targets=targets,
                    fast_state=self._fast_state,
                    position_offset=self._token_offset,
                )
            if out.loss is None:
                raise RuntimeError("model produced no training loss")
            loss_value = float(out.loss.detach().float().cpu())
            if not math.isfinite(loss_value):
                self._skipped_steps += 1
                print(
                    f"[warn] non-finite loss at step {self.step}; "
                    f"skipping (total skipped={self._skipped_steps}) and resetting stream state."
                )
                self.optimizer.zero_grad(set_to_none=True)
                self._fast_state = None
                self._token_offset = 0
                self.step += 1
                if self._skipped_steps >= 25:
                    raise RuntimeError(
                        "25 non-finite losses; refusing to spin. Lower --lr or disable retrieval."
                    )
                continue

            if self.scaler is not None:
                self.scaler.scale(out.loss).backward()
                self.scaler.unscale_(self.optimizer.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.trainable_parameters(), cfg.grad_clip
                )
                self.scaler.step(self.optimizer.optimizer)
                self.scaler.update()
            else:
                out.loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.trainable_parameters(), cfg.grad_clip
                )
                self.optimizer.step()

            # On TPU the forward/backward/optimizer graph is lazy.  Execute it
            # once per step before reading metrics or carrying fast state.
            mark_step(self.device)

            self._fast_state = {k: v.detach() for k, v in out.fast_state.items()}
            self._token_offset += int(input_ids.shape[1])
            self.loss_window.append(loss_value)
            self._sync_growth_metrics(out)
            self.scheduler.step()


            self.step += 1
            self._maybe_watch_vram()
            self._maybe_grow()

            every = int(cfg.self_feedback_every)
            if every > 0 and self.step % every == 0:
                self._self_feedback()

            if self.step % max(1, int(cfg.log_every)) == 0 or self.step == 1:
                grad_value = grad_norm.detach().float().cpu().item() if torch.is_tensor(grad_norm) else float(grad_norm)
                record = self._record(out, loss_value, grad_value)
                self._log(record)
            if int(cfg.save_every) > 0 and self.step % int(cfg.save_every) == 0:
                path = self._save(f"checkpoint_step_{self.step}.pt")
                print(f"[save] {path}")

        elapsed = time.time() - start
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        if stop_reason is None:
            stop_reason = "max_steps"
        final = self._save("final.pt")
        summary = {
            "steps": int(self.step),
            "tokens_seen": int(self.tokens_seen),
            "elapsed_sec": float(elapsed),
            "stop_reason": str(stop_reason),
            "tokens_per_sec": float(max(0, self.tokens_seen - self._session_start_tokens) / max(1e-9, elapsed)),
            "est_cost_usd": float(elapsed / 3600.0 * float(cfg.hourly_rate)),
            "device": str(self.device),
            "final_params": int(self.model.parameter_count()),
            "final_d_model": int(self.model.d_model),
            "final_layers": int(len(self.model.base_blocks)),
            "growth_events": self.growth_events,
            "self_feedback": self.feedback_events,
            "final_checkpoint": final,
        }
        with open(os.path.join(cfg.out_dir, "run_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        with open(os.path.join(cfg.out_dir, "telemetry.json"), "w", encoding="utf-8") as fh:
            json.dump(self.telemetry, fh, indent=2)
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
        print(f"[done] {self.step} steps, {self.tokens_seen:,} tokens in {elapsed:.1f}s -> {cfg.out_dir}")
        return self.telemetry


def train_one_pass(
    cfg: Optional[TrainConfig] = None,
    resume_path: Optional[str] = None,
) -> OnePassTrainer:
    """Convenience entry point used by tests and scripts."""
    trainer = OnePassTrainer(cfg or TrainConfig(), resume_path=resume_path)
    trainer.train()
    return trainer


def _even_width_plan(d: int) -> Tuple[int, ...]:
    raw = [d, d + d // 2, d * 2, d * 3]
    plan = []
    for w in raw:
        w = int(w) + (int(w) % 2)
        if w not in plan:
            plan.append(w)
    return tuple(sorted(plan))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="One-pass streaming TTT + PNE trainer")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--dataset", choices=["synthetic", "memory", "hf"], default="synthetic")
    parser.add_argument("--memory-fill", type=int, default=32)
    parser.add_argument("--memory-answer-len", type=int, default=8)
    parser.add_argument("--hf-dataset", default=None)
    parser.add_argument("--hf-config", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-text-column", default="text")
    parser.add_argument("--strict-data", action="store_true",
                        help="abort instead of falling back to synthetic data")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-layers", type=int, default=8)
    parser.add_argument("--growth-mode", choices=["alternate", "width_first", "depth_first"], default="alternate")
    parser.add_argument("--min-steps-before-growth", type=int, default=300)
    parser.add_argument("--cooldown", type=int, default=200)
    parser.add_argument("--vram-budget-gb", type=float, default=8.0)
    parser.add_argument("--offload-frozen", action="store_true")
    parser.add_argument("--self-feedback-every", type=int, default=250)
    parser.add_argument("--self-feedback-max-new", type=int, default=48)
    parser.add_argument("--critic-threshold", type=float, default=0.9)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--alpha-init", type=float, default=0.0)
    parser.add_argument("--ttt-next-target", action="store_true")
    parser.add_argument("--no-growth", action="store_true")
    parser.add_argument("--max-hours", type=float, default=0.0,
                        help="stop gracefully after this many wall-clock hours (0 = off)")
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="stop gracefully after this many stream tokens (0 = off)")
    parser.add_argument("--hourly-rate", type=float, default=0.0,
                        help="rental price used only for the est_cost_usd telemetry")
    parser.add_argument("--keep-checkpoints", type=int, default=0,
                        help="keep only the newest N periodic checkpoints (0 = keep all)")
    parser.add_argument("--resume", default=None,
                        help="resume model/optimizer/stream state from a checkpoint")
    parser.add_argument("--retrieval-window", type=int, default=256,
                        help="causal content-attention window; 0 disables the branch")
    parser.add_argument("--retrieval-alpha-init", type=float, default=0.1)
    parser.add_argument("--retrieval-scale-init", type=float, default=4.0)
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--loop-min-steps", type=int, default=2)
    parser.add_argument("--halt-bias-init", type=float, default=-1.0)
    parser.add_argument("--halt-entropy-weight", type=float, default=0.01)
    parser.add_argument("--no-loop-step-embed", action="store_true")
    parser.add_argument("--state-reset-every", type=int, default=0,
                        help="reset fast state and position offset every N steps (0 = never)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    model_cfg = ModelConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.layers,
        seq_len=args.seq_len,
        ttt_chunk_size=min(64, args.seq_len),
        pos_encoding_dim=min(64, args.d_model),
        alpha_init=args.alpha_init,
        ttt_next_target=args.ttt_next_target,
        retrieval_window=(0 if args.no_retrieval else args.retrieval_window),
        retrieval_alpha_init=args.retrieval_alpha_init,
        retrieval_scale_init=args.retrieval_scale_init,
        loop_min_steps=args.loop_min_steps,
        halt_bias_init=args.halt_bias_init,
        halt_entropy_weight=args.halt_entropy_weight,
        loop_step_embed=not args.no_loop_step_embed,
    )
    growth_cfg = GrowthConfig(
        width_plan=_even_width_plan(args.d_model),
        max_layers=args.max_layers,
        growth_mode=args.growth_mode,
        min_steps_before_growth=(10**9 if args.no_growth else args.min_steps_before_growth),
        growth_cooldown=args.cooldown,
        vram_budget_gb=args.vram_budget_gb,
        offload_frozen=args.offload_frozen,
    )
    cfg = TrainConfig(
        lr=args.lr,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_steps=args.steps,
        dataset=args.dataset,
        memory_fill=args.memory_fill,
        memory_answer_len=args.memory_answer_len,
        hf_dataset=args.hf_dataset,
        hf_config=args.hf_config,
        hf_split=args.hf_split,
        hf_text_column=args.hf_text_column,
        strict_data=args.strict_data,
        device=args.device,
        use_amp=not args.no_amp,
        amp_dtype=args.amp_dtype,
        log_every=args.log_every,
        save_every=args.save_every,
        max_hours=args.max_hours,
        max_tokens=args.max_tokens,
        hourly_rate=args.hourly_rate,
        keep_checkpoints=args.keep_checkpoints,
        state_reset_every=args.state_reset_every,
        out_dir=args.out_dir,
        tensorboard=not args.no_tensorboard,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        self_feedback_every=args.self_feedback_every,
        self_feedback_max_new=args.self_feedback_max_new,
        critic_threshold=args.critic_threshold,
        model=model_cfg,
        growth=growth_cfg,
    )
    train_one_pass(cfg, resume_path=args.resume)


if __name__ == "__main__":
    main()


__all__ = [
    "OnePassTrainer",
    "CosineRestartScheduler",
    "SyntheticLogicStream",
    "HFStreamingTextStream",
    "build_stream",
    "verify_trajectory",
    "train_one_pass",
    "main",
]