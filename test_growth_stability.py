"""Growth-stability regression tests for the infinite adaptive LM.

Covered:

1. ``widen_model`` is exactly function preserving (< 1e-5 logit delta),
   preserves the ``Parameter`` identity, the AdamW moments (padded) and
   remains trainable afterwards (the historical autograd bug).
2. ``add_layer`` is exactly function preserving (zero-init gates), receives
   non-zero alpha gradients, and leaves the previous blocks untouched.
3. muP width scaling of the per-group learning rate after growth.
4. Fast weights are detached, carry across streaming batches and stay
   inside the Frobenius budget ``||W_fast|| / sqrt(D) <= 1``.
5. The self-feedback verifier and the cosine-with-restarts scheduler.
6. A 500-step continuous stream with repeated width/depth growth: no NaNs,
   finite losses, bounded fast weights and a valid final architecture.

Run with ``python test_growth_stability.py`` (CPU is fine).
"""

from __future__ import annotations

import math
import os
import tempfile
import traceback
from typing import Callable, Dict, List, Tuple

import torch

from config import GrowthConfig, ModelConfig, TrainConfig
from layers.norms_and_mup import DynamicAdamW
from layers.ttt_block import init_fast_state
from model import InfiniteAdaptiveLM
from trainer_one_pass import CosineRestartScheduler, OnePassTrainer, verify_trajectory


VOCAB = 64
SEQ = 16
BATCH = 2
TOL = 1e-5


def _model_cfg(layers: int = 2) -> ModelConfig:
    return ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=layers,
        mlp_ratio=2.0,
        seq_len=SEQ,
        ttt_chunk_size=8,
        K_max=2,
        pos_encoding_dim=8,
        critic_weight=0.1,
    )


def _growth_cfg(widths: Tuple[int, ...] = (32, 48, 64), max_layers: int = 3) -> GrowthConfig:
    return GrowthConfig(
        width_plan=widths,
        max_layers=max_layers,
        plateau_window=8,
        plateau_tol=10.0,
        surprise_threshold=0.0,
        min_steps_before_growth=10,
        growth_cooldown=10,
        vram_budget_gb=1.0,
    )


def _build(seed: int = 0, layers: int = 2) -> Tuple[InfiniteAdaptiveLM, DynamicAdamW]:
    torch.manual_seed(seed)
    model = InfiniteAdaptiveLM(_model_cfg(layers), _growth_cfg())
    optimizer = DynamicAdamW(
        model, base_lr=1e-3, ref_width=32, weight_decay=0.1, betas=(0.9, 0.95)
    )
    model.attach_optimizer(optimizer)
    return model, optimizer


def _state_dict(model: InfiniteAdaptiveLM, seed: int = 123) -> Dict[str, torch.Tensor]:
    return {
        block.state_key: init_fast_state(BATCH, model.d_model, "cpu", seed=seed + i)
        for i, block in enumerate(model.base_blocks)
    }


def _batch(seed: int = 7) -> Tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (BATCH, SEQ), generator=generator)
    targets = torch.randint(0, VOCAB, (BATCH, SEQ), generator=generator)
    return ids, targets


def _train_steps(model: InfiniteAdaptiveLM, optimizer: DynamicAdamW, n: int = 2) -> None:
    model.train()
    for step in range(n):
        ids, targets = _batch(seed=11 + step)
        optimizer.zero_grad(set_to_none=True)
        out = model(ids, targets=targets)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _close(a: torch.Tensor, b: torch.Tensor, tol: float = TOL) -> bool:
    return bool(torch.allclose(a.float(), b.float(), atol=tol, rtol=tol))


# ---------------------------------------------------------------------------
# 1. Width growth
# ---------------------------------------------------------------------------

def test_widen_preserves_logits_and_adam() -> None:
    model, optimizer = _build(seed=1)
    _train_steps(model, optimizer, 2)

    q_weight = model.base_blocks[0].ttt.q_proj.weight
    before_state = {
        key: value.detach().clone()
        for key, value in optimizer.state[q_weight].items()
        if torch.is_tensor(value)
    }
    assert "exp_avg" in before_state and "exp_avg_sq" in before_state
    old_shape = tuple(q_weight.shape)

    model.eval()
    ids, targets = _batch(seed=3)
    fast0 = _state_dict(model)
    with torch.no_grad():
        out_before = model(ids, targets=targets, fast_state=fast0, position_offset=0)
        logits_before = out_before.logits.clone()

    assert model.widen_model(48), "widen_model reported failure"
    assert model.d_model == 48
    assert q_weight is model.base_blocks[0].ttt.q_proj.weight, "Parameter identity changed"
    assert q_weight.shape == (48, 48), q_weight.shape
    assert model.head_expand is not None

    with torch.no_grad():
        out_after = model(ids, targets=targets, fast_state=fast0, position_offset=0)
        logits_after = out_after.logits.clone()

    delta = float((logits_before - logits_after).abs().max())
    assert _close(logits_before, logits_after), f"width growth changed logits by {delta:.3e}"
    print(f"    width logit delta: {delta:.3e}")

    # Fast state was padded and every block now reports the wider state.
    for block in model.base_blocks:
        state = out_after.fast_state[block.state_key]
        assert state.shape == (BATCH, 48, 48), state.shape
        assert not state.requires_grad
        assert torch.isfinite(state).all()

    # AdamW moments survived with the correct shape and zero-padded borders.
    after_state = optimizer.state[q_weight]
    assert after_state, "optimizer lost the state for a preserved parameter"
    exp_avg = after_state["exp_avg"]
    exp_avg_sq = after_state["exp_avg_sq"]
    assert exp_avg.shape == (48, 48), exp_avg.shape
    assert exp_avg_sq.shape == (48, 48), exp_avg_sq.shape
    assert _close(exp_avg[: old_shape[0], : old_shape[1]], before_state["exp_avg"])
    assert float(exp_avg[old_shape[0] :, :].abs().max()) == 0.0
    assert float(exp_avg[:, old_shape[1] :].abs().max()) == 0.0
    assert int(after_state["step"]) == 2, after_state["step"]

    # The historical failure mode: a step after growth used to crash with a
    # shape mismatch in TBackward.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(ids, targets=targets, fast_state=fast0)
    out.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert math.isfinite(float(out.loss.detach()))
    print("    post-growth backward/step: ok")


# ---------------------------------------------------------------------------
# 2. Depth growth
# ---------------------------------------------------------------------------

def test_add_layer_preserves_logits_and_learns() -> None:
    model, optimizer = _build(seed=2)
    _train_steps(model, optimizer, 2)
    model.eval()
    ids, targets = _batch(seed=5)
    fast0 = _state_dict(model)

    with torch.no_grad():
        logits_before = model(ids, targets=targets, fast_state=fast0).logits.clone()

    layers_before = len(model.base_blocks)
    assert model.add_layer(), "add_layer reported failure"
    assert len(model.base_blocks) == layers_before + 1
    new_block = model.base_blocks[-1]
    assert float(new_block.ttt.alpha.detach()) == 0.0
    assert float(new_block.mlp.alpha.detach()) == 0.0

    with torch.no_grad():
        logits_after = model(ids, targets=targets, fast_state=fast0).logits.clone()
    delta = float((logits_before - logits_after).abs().max())
    assert _close(logits_before, logits_after), f"add_layer changed logits by {delta:.3e}"
    print(f"    depth logit delta: {delta:.3e}")

    # The new block must actually learn: both gated branches need gradients.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(ids, targets=targets, fast_state=fast0)
    out.loss.backward()
    ttt_grad = new_block.ttt.alpha.grad
    mlp_grad = new_block.mlp.alpha.grad
    assert ttt_grad is not None and float(ttt_grad.abs()) > 0.0
    assert mlp_grad is not None and float(mlp_grad.abs()) > 0.0
    print(f"    new-layer alpha grads: ttt={float(ttt_grad):+.3e} mlp={float(mlp_grad):+.3e}")
    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert float(new_block.ttt.alpha.detach()) != 0.0
    print("    new layer took a non-zero update: ok")


# ---------------------------------------------------------------------------
# 3. muP learning-rate scaling
# ---------------------------------------------------------------------------

def test_mup_width_scaling() -> None:
    model, optimizer = _build(seed=3)
    optimizer.apply_lr_factor(1.0)

    def group_lr(name: str) -> float:
        return float(next(g for g in optimizer.param_groups if g["name"] == name)["lr"])

    assert math.isclose(group_lr("mlp"), 1e-3, rel_tol=1e-6), group_lr("mlp")
    assert math.isclose(group_lr("ttt"), 1e-3, rel_tol=1e-6)
    assert model.widen_model(48)
    optimizer.apply_lr_factor(1.0)
    assert math.isclose(group_lr("mlp"), 1e-3 * 32.0 / 48.0, rel_tol=1e-6), group_lr("mlp")
    assert math.isclose(group_lr("ttt"), 1e-3 * 32.0 / 48.0, rel_tol=1e-6)
    # Norms and gates are width independent.
    assert math.isclose(group_lr("norms"), 5e-4, rel_tol=1e-6), group_lr("norms")
    print("    muP 1/width learning-rate scaling: ok")


# ---------------------------------------------------------------------------
# 4. Fast-weight invariants
# ---------------------------------------------------------------------------

def test_fast_weight_bounded_and_detached() -> None:
    model, optimizer = _build(seed=4)
    model.eval()
    ids, targets = _batch(seed=9)
    state: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for _ in range(8):
            out = model(ids, targets=targets, fast_state=state)
            state = out.fast_state
            for block in model.base_blocks:
                w = state[block.state_key]
                assert w.shape[-1] == model.d_model
                assert not w.requires_grad, "fast weights must be detached"
                assert torch.isfinite(w).all()
                normalized = w.float().flatten(1).norm(dim=1).mean() / math.sqrt(model.d_model)
                assert float(normalized) <= 1.0 + 1e-4, float(normalized)
    print("    fast weights: detached, finite and within the Frobenius budget")


# ---------------------------------------------------------------------------
# 5. Verifier + scheduler
# ---------------------------------------------------------------------------

def test_verifier_and_scheduler() -> None:
    assert verify_trajectory(b"def f(x):\n    return x + 1\n")[0]
    valid, reason = verify_trajectory(b"def f(x):\n    return (x + 1\n")
    assert not valid and reason in ("brackets", "unclosed-brackets"), (valid, reason)
    assert not verify_trajectory(bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))[0]
    assert not verify_trajectory(b"the the the the the the the the the the")[0]

    model, optimizer = _build(seed=5)
    scheduler = CosineRestartScheduler(optimizer, warmup_steps=10, total_steps=100)
    assert math.isclose(scheduler.factor_at(0), 0.1, rel_tol=1e-6)
    for _ in range(6):
        scheduler.step()
    assert scheduler._cycle_t == 6
    scheduler.restart(warmup_steps=5)
    assert scheduler._cycle_t == 0 and scheduler.restarts == 1
    assert math.isclose(
        optimizer.param_groups[0]["lr"],
        optimizer.param_groups[0]["base_lr"] * scheduler.last_factor,
        rel_tol=1e-6,
    )
    print("    verifier and cosine-restart scheduler: ok")


# ---------------------------------------------------------------------------
# 6. 500 continuous streaming steps with growth
# ---------------------------------------------------------------------------

def test_500_streaming_steps() -> None:
    with tempfile.TemporaryDirectory(prefix="infinite_lm_test_") as out_dir:
        cfg = TrainConfig(
            lr=3e-4,
            batch_size=BATCH,
            seq_len=SEQ,
            max_steps=500,
            device="cpu",
            use_amp=False,
            log_every=25,
            save_every=0,
            out_dir=out_dir,
            tensorboard=False,
            warmup_steps=10,
            self_feedback_every=0,
            state_reset_every=0,
            model=_model_cfg(),
            growth=_growth_cfg(),
        )
        trainer = OnePassTrainer(cfg)
        telemetry = trainer.train()

        assert trainer.step == 500, trainer.step
        assert trainer.tokens_seen == 500 * BATCH * SEQ, trainer.tokens_seen
        assert len(telemetry) >= 15, len(telemetry)
        for record in telemetry:
            assert math.isfinite(record["loss"]), record
            assert record["loss"] > 0.0
            assert math.isfinite(record["avg_loop_steps"])
            assert 1.0 - 1e-6 <= record["avg_loop_steps"] <= 2.0 + 1e-6
            assert record["fast_weight_norm"] <= 1.0 + 1e-4, record["fast_weight_norm"]
            assert record["param_count"] > 0

        assert len(trainer.growth_events) >= 3, trainer.growth_events
        assert max(r["num_layers"] for r in telemetry) >= 3
        assert len({r["current_dim"] for r in telemetry}) >= 2
        assert trainer.model.d_model == 64, trainer.model.d_model
        assert len(trainer.model.base_blocks) == 3

        for name, param in trainer.model.named_parameters():
            assert torch.isfinite(param).all(), f"non-finite parameter: {name}"
        assert trainer._fast_state is not None
        for key, value in trainer._fast_state.items():
            assert torch.isfinite(value).all(), key

        for group in trainer.optimizer.param_groups:
            for param in group["params"]:
                state = trainer.optimizer.state.get(param)
                if state:
                    for moment in ("exp_avg", "exp_avg_sq"):
                        if moment in state:
                            assert state[moment].shape == param.shape, (moment, param.shape)

        assert os.path.exists(os.path.join(out_dir, "final.pt"))
        assert os.path.exists(os.path.join(out_dir, "metrics.jsonl"))
        assert os.path.exists(os.path.join(out_dir, "run_summary.json"))
        print(
            f"    500 steps ok: dims={[r['current_dim'] for r in telemetry]} "
            f"layers={[r['num_layers'] for r in telemetry]}"
        )


# ---------------------------------------------------------------------------
# 7. Controlled self-feedback update path
# ---------------------------------------------------------------------------

def test_self_feedback_update_path() -> None:
    import trainer_one_pass as trainer_module

    with tempfile.TemporaryDirectory(prefix="infinite_lm_fb_") as out_dir:
        cfg = TrainConfig(
            lr=1e-3,
            batch_size=BATCH,
            seq_len=SEQ,
            max_steps=10,
            device="cpu",
            use_amp=False,
            log_every=100,
            save_every=0,
            out_dir=out_dir,
            tensorboard=False,
            warmup_steps=2,
            self_feedback_every=1,
            self_feedback_max_new=12,
            critic_threshold=-1.0,
            model=_model_cfg(),
            growth=_growth_cfg(),
        )
        trainer = OnePassTrainer(cfg)
        original = trainer_module.verify_trajectory
        trainer_module.verify_trajectory = lambda tokens: (True, "ok")
        try:
            before = {
                name: param.detach().clone()
                for name, param in trainer.model.named_parameters()
                if param.requires_grad
            }
            trainer._self_feedback()
        finally:
            trainer_module.verify_trajectory = original

        event = trainer.feedback_events[-1]
        assert event["accepted"], event
        assert event.get("trained") is True, event
        assert event["critic_score"] >= -1.0
        changed = any(
            not torch.equal(before[name], param.detach())
            for name, param in trainer.model.named_parameters()
            if name in before
        )
        assert changed, "accepted self-feedback did not update any weight"

        # With a strict threshold the same rollout must be rejected and leave
        # the weights untouched.
        trainer.cfg.critic_threshold = 1.1
        snapshot = {
            name: param.detach().clone()
            for name, param in trainer.model.named_parameters()
            if param.requires_grad
        }
        trainer_module.verify_trajectory = lambda tokens: (True, "ok")
        try:
            trainer._self_feedback()
        finally:
            trainer_module.verify_trajectory = original
        assert not trainer.feedback_events[-1]["accepted"]
        for name, param in trainer.model.named_parameters():
            if name in snapshot:
                assert torch.equal(snapshot[name], param.detach()), name
    print("    gated self-feedback: accepted update and strict rejection both ok")


# ---------------------------------------------------------------------------
# 8. Freezing / low-precision / optimizer-state drop
# ---------------------------------------------------------------------------

def test_freeze_block_path() -> None:
    model, optimizer = _build(seed=6)
    _train_steps(model, optimizer, 1)
    block = model.base_blocks[0]
    assert any(param in optimizer.state for param in block.parameters())

    model.freeze_block(block, dtype=torch.float16)
    assert not any(param.requires_grad for param in block.parameters())
    if next(block.parameters()).device.type == "cuda":
        assert next(block.parameters()).dtype == torch.float16
    assert all(param not in optimizer.state for param in block.parameters())

    ids, targets = _batch(seed=13)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(ids, targets=targets)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert all(param.grad is None for param in block.parameters())
    assert any(param.grad is not None for param in model.trainable_parameters())
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    offloaded = model.base_blocks[1]
    model.freeze_block(offloaded, offload=True)
    assert offloaded._offloaded and offloaded._frozen_dtype == torch.float32
    out = model(ids, targets=targets)
    assert torch.isfinite(out.loss.detach())
    out.loss.backward()
    assert all(param.grad is None for param in offloaded.parameters())
    optimizer.zero_grad(set_to_none=True)
    print("    frozen fp16 block and CPU-offloaded block: forward/backward/state drop ok")


def main() -> int:
    torch.set_num_threads(2)
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("widen preserves logits / AdamW state", test_widen_preserves_logits_and_adam),
        ("add_layer preserves logits / learns", test_add_layer_preserves_logits_and_learns),
        ("muP width scaling", test_mup_width_scaling),
        ("fast-weight invariants", test_fast_weight_bounded_and_detached),
        ("verifier + scheduler", test_verifier_and_scheduler),
        ("500 streaming steps with growth", test_500_streaming_steps),
        ("controlled self-feedback", test_self_feedback_update_path),
        ("freeze / low precision", test_freeze_block_path),
    ]
    failures = 0
    for name, test in tests:
        print(f"[test] {name}")
        try:
            test()
            print(f"[PASS] {name}")
        except Exception:
            failures += 1
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(f"[result] {len(tests) - failures}/{len(tests)} passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())