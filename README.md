---
license: apache-2.0
library_name: pytorch
tags:
  - ttt
  - test-time-training
  - looped-transformer
  - progressive-neural-expansion
  - research
---

# Infinite Adaptive LM

A self-stabilising, infinitely scalable language model that learns **during** the
stream, not just in a fixed offline epoch.  Four mechanisms live in one small,
readable PyTorch repository:

1. **TTT-Linear fast weights** learn a key -> value associative memory with a
   bounded gradient step inside every causal micro-chunk.  The detached state is
   carried across batches, so the model keeps adapting over an unbounded stream.
2. **Looped reasoning depth** re-applies one shared block up to `K_max` times,
   with an Adaptive Computation Time halting gate and a ponder cost.
3. **Progressive Neural Expansion (PNE)** grows width (Net2Wider,
   function-preserving) and depth (zero-init blocks) when the loss plateaus while
   the fast-weight update signal stays high.  A 75%-of-budget VRAM watchdog
   freezes/compresses/offloads the oldest layers instead of crashing.
4. **Controlled self-feedback** scores its own rollouts with a critic and a
   deterministic syntax verifier; only rollouts above a strict threshold are
   allowed to update the weights.

Everything runs on a single consumer GPU (8-16 GB, CUDA + bf16 AMP), a single
TPU v5e chip (PyTorch/XLA, bf16), or CPU in float32 for debugging and tests.
There are no placeholders, TODOs or external model dependencies.

---

## Files

| File | Contents |
| --- | --- |
| `config.py` | `ModelConfig`, `GrowthConfig`, `TrainConfig`, `resolve_device()`. |
| `accelerator.py` | CUDA/CPU/XLA portability: autocast, XLA `mark_step`, memory stats, checkpoint tensor moves. |
| `layers/norms_and_mup.py` | Growable frozen-core `RMSNorm`, muP init / lr scaling, `grow_linear`, `grow_embedding`, `DynamicAdamW`. |
| `layers/ttt_block.py` | `StabilizedGrowableTTTBlock` (TTT-Linear), `StabilizedMLPBlock`, `TTTMLPBlock` (freeze / low precision / CPU offload). |
| `layers/looped_core.py` | `ReasoningBlock` and `LoopedReasoningCore` (ACT). |
| `layers/__init__.py` | Public layer exports. |
| `model.py` | `InfiniteAdaptiveLM`, `CriticHead`, `HeadExpansion`, `PNEManager`. |
| `trainer_one_pass.py` | Endless `IterableDataset`s (synthetic code, in-context copy, HF text), one-pass training loop, growth triggers, VRAM watchdog, self-feedback, cosine restarts, telemetry, checkpoints, CLI. |
| `baseline.py` | Vanilla causal transformer reference (3.74 M params at the default size) and its training loop. |
| `eval_memory.py` | Answer-position accuracy for the in-context copy task. |
| `sample.py` | Load a grown checkpoint by replaying its growth events, then sample. |
| `test_growth_stability.py` | Exactness, AdamW-state, 500-step stream and self-feedback/freeze regression tests. |
| `scripts/remote_bootstrap.sh` | Fresh Linux GPU bootstrap (torch cu128, sm_120 verification). |
| `scripts/run_5090.sh` | Capped 100M-token, 126M-parameter RTX 5090 run. |
| `scripts/smoke_5090.py` | GPU / bf16 / SDPA / full-model forward-backward preflight. |
| `scripts/upload_to_hf.py` | Push the source snapshot to the private HF repo. |
| `scripts/5090_RUNBOOK.md` | Exact SSH/bootstrap/monitor/collect commands and budget. |
| `scripts/tpu_v5e_bootstrap.sh` | Fresh TPU v5e-1 venv, matched torch/torch_xla, XLA verify. |
| `scripts/smoke_tpu_v5e.py` | 126M-model XLA forward/backward/optimizer preflight. |
| `scripts/run_tpu_v5e.sh` | Budget-capped 100M-token TPU v5e-1 run. |
| `scripts/tpu_v5e_oneshot.sh` | Bootstrap + TPU check + full smoke + train in one command. |
| `scripts/TPU_V5E_RUNBOOK.md` | TPU create/ssh/bootstrap/smoke/tmux/collect/delete. |
| `requirements.txt` | Core and optional dependencies. |

---

## Quick start

```bash
pip install -r requirements.txt

# 8/8 regression tests (CPU, ~15-20 s)
python test_growth_stability.py

# One-pass streaming run (default 4 x 256 model, synthetic code/math stream)
python trainer_one_pass.py --steps 2000 --out-dir runs/base

# Real HuggingFace streaming text (falls back to synthetic if offline)
python trainer_one_pass.py --dataset hf --hf-dataset wikitext \
    --hf-config wikitext-2-raw-v1 --steps 5000 --out-dir runs/hf

# Reference transformer on the same stream, and the in-context copy task
python baseline.py --dataset synthetic --steps 2000 --batch-size 16 --out-dir runs/baseline_synth
python trainer_one_pass.py --dataset memory --steps 1200 --batch-size 32 \
    --seq-len 129 --d-model 128 --layers 2 --max-layers 2 --no-growth \
    --alpha-init 0 --retrieval-window 129 --retrieval-alpha-init 0.5 \
    --state-reset-every 1 --lr 3e-4 --no-amp --out-dir runs/memory
python eval_memory.py --ttt runs/memory/final.pt --seq-len 129 --batch-size 32

# Single TPU v5e chip (Google Cloud TPU VM): see scripts/TPU_V5E_RUNBOOK.md
bash scripts/tpu_v5e_bootstrap.sh
source .venv/bin/activate && export PJRT_DEVICE=TPU
python scripts/smoke_tpu_v5e.py --full
bash scripts/run_tpu_v5e.sh
```

## Colab TPU v5e-1

Colab’s free TPU runtime is now `v5e-1` (16 GB HBM).  Select
**Runtime → Change runtime type → TPU v5e-1**, then run this single cell.
It clones the public source mirror, installs a matched PyTorch 2.8 stack into
Colab's existing Python 3.13 interpreter (no `venv`: Colab has no `ensurepip`,
and `torch_xla` needs the same interpreter that owns the TPU runtime), removes
Colab's incompatible `torch-tpu` backend plugin, runs the full 126M smoke test,
and launches a 1.5 h / 75M-token run in the background.

```bash
%%bash
set -euo pipefail
REPO=/content/apeiron-lm
rm -rf "$REPO/.venv"
if [ ! -d "$REPO/.git" ]; then
  rm -rf "$REPO"
  git clone -q https://github.com/Yashhh999/apeiron-lm.git "$REPO"
fi
cd "$REPO"
git pull -q --ff-only || true

OUT_DIR=${OUT_DIR:-runs/colab_tpu}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_HOURS=${MAX_HOURS:-1.5}
MAX_TOKENS=${MAX_TOKENS:-75000000}
mkdir -p "$OUT_DIR"
if [ -f "$OUT_DIR/train.pid" ] && kill -0 "$(cat "$OUT_DIR/train.pid")" 2>/dev/null; then
  echo "[colab] training already running (pid $(cat "$OUT_DIR/train.pid"))"
  exit 0
fi

export PJRT_DEVICE=TPU
export TORCH_DEVICE_BACKEND_AUTOLOAD=${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}
python -m pip install -q --upgrade pip
# Colab ships torch-tpu 0.2.0, which auto-registers as a torch device backend and
# breaks `import torch` once torch is down-pinned for PyTorch/XLA. Remove it.
python -m pip uninstall -y -q torch-tpu torch_tpu >/dev/null 2>&1 || true
python -m pip install -q --no-cache-dir "torch==2.8.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q --no-cache-dir "torch_xla[tpu]==2.8.0" -f https://storage.googleapis.com/libtpu-releases/index.html

python - <<'PY'
import torch, torch_xla
import torch_xla.core.xla_model as xm
d = xm.xla_device()
hw = xm.xla_device_hw(d)
print(f"[colab] torch={torch.__version__} xla={torch_xla.__version__} device={d} hw={hw}")
assert "TPU" in hw.upper(), f"not a TPU runtime: {hw}"
PY

python scripts/smoke_tpu_v5e.py --full --batch-size "$BATCH_SIZE"

export OUT_DIR BATCH_SIZE MAX_HOURS MAX_TOKENS VENV_DIR=
nohup bash scripts/run_tpu_v5e.sh >"$OUT_DIR/launcher.log" 2>&1 &
echo $! >"$OUT_DIR/train.pid"
sleep 5
echo "[colab] training pid=$(cat "$OUT_DIR/train.pid")"
echo "[colab] monitor: tail -f $PWD/$OUT_DIR/train.log"
tail -n 20 "$OUT_DIR/train.log" 2>/dev/null || true
```

If the smoke test reports `RESOURCE_EXHAUSTED`, rerun with `BATCH_SIZE=4`;
everything else stays the same.  Colab disconnects end the runtime and the
background process, so download `runs/colab_tpu/final.pt` after the run.

---


The default model starts with **3.8 M parameters** (4 layers, `d_model=256`),
grows to 8 layers / `d_model=768` by plan, and uses byte-level tokens (vocab 256)
so no tokenizer download is required.  `trainer_one_pass.py --help` lists all
overrides (growth mode, VRAM budget, AMP dtype, self-feedback cadence, ...).

Outputs in `--out-dir`:

* `metrics.jsonl` - one telemetry record per `--log-every` steps,
* `telemetry.json`, `run_summary.json`, `config.json`,
* `final.pt`, `checkpoint_step_*.pt` (model + optimizer + config),
* `tb/` when TensorBoard is installed and enabled.

---

## 1. TTT-Linear fast weights

For each sequence, a per-block state `W_fast` of shape `[B, D, D]` (float32) is
updated with one self-supervised step per causal micro-chunk of `C` tokens:

```
q, k, v = proj_q(x), proj_k(x), proj_v(x)      # pre-RMSNorm(x)
pred    = W_fast @ k
err     = pred - v
dW      = err @ k^T / C
W_fast  = f * W_fast - eta * dW                  # f in [0.98, 0.995]
W_fast  = W_fast / max(1, ||W_fast||_F / sqrt(D))
```

The read-out for a chunk is computed **before** that chunk updates `W_fast`, so
the block is strictly causal.  `W_fast` is returned detached and re-used by the
next batch; the graph never grows.  Updates are kept differentiable with respect
to `q/k/v` projections so the block learns *how* to remember.  The Frobenius
clip is applied to the state at every chunk, bounding the fast memory at
`||W_fast||_F <= sqrt(D)`.

Q and K are L2-normalised.  To make growth exact, the norm is computed over the
**creation width** (`qk_core_dim`); new coordinates therefore cannot rescale the
old key/query directions.  A block-triangular mask (`grad[:core, core:] = 0`)
keeps new coordinates from writing back into old memory rows while still letting
them read the old memory.  This is what makes widening a ~`6e-7` identity instead
of a few `1e-4`.

### 1.1 Content retrieval branch

A fast-weight memory is good at compressing recent context, but exact recall of
a token from 40-250 positions ago is an associative lookup, not a gradient step.
Each TTT block therefore has a **causal windowed attention branch** alongside the
fast weights:

```
rq, rk, rv = retrieval_q(h), retrieval_k(h), retrieval_v(h)
scores      = (normalize(rq) @ normalize(rk)^T) * exp(log_scale) / sqrt(head_dim)
retrieval   = softmax(mask(scores)) @ rv
out         = x + alpha_ttt * ttt_delta + alpha_retrieval * retrieval_norm(retrieval)
```

The branch has its **own** q/k/v/out projections and its **own residual gate**.
Sharing the TTT projections, or putting retrieval inside the TTT alpha gate,
silently disables retrieval while the fast-weight path is cold.  The log-scale
is learnable and starts at `retrieval_scale_init * sqrt(head_dim)`; without it
the normalised cosine logits stay nearly uniform.  The window defaults to 256
and every projection grows exactly with PNE width.

Copy-task result with `d_model=128`, 2 blocks, **1.2k steps**, two-loop
minimum, TTT gate off and retrieval gate 0.5:

```
model          CE(all)   CE(answer)   acc(answer)
TTT + PNE       0.2029       0.0096         1.000
```

The original TTT-only model stalled at ~3% answer accuracy on the same stream,
so this branch is the difference between "memorises local filler" and "actually
copies the value".

## 2. Looped reasoning core (ACT)

A shared token-wise block is applied up to `K_max` times:

```
h_{k+1} = h_k + alpha * block(h_k)
p_k     = sigmoid(halt_head(RMSNorm(h_{k+1})))
w_k     = p_k * prod_{j<k}(1 - p_j)
out     = sum_k w_k * h_k + (1 - sum_k w_k) * h_{last}
ponder  = sum_k mean(1 - cumulative_k)
```

The gated branch starts at `alpha = 0`, so the core is an exact identity at
initialisation (and so is every newly added block).  During training the full
differentiable mixture is used; inference exits as soon as every token has
crossed `halt_threshold`.  `average_loop_steps` in the telemetry is the expected
depth per token (always in `[1, K_max]`, including residual halting mass).

Two details keep the loop from collapsing to one step immediately:

* a learned **step embedding** is added before every reasoning pass and before
  the halt head, so iteration 1 and iteration 2 are not the same function;
* training and inference enforce `loop_min_steps=2` (set it to 1 for a strict
  compute/quality ablation), and the halt head starts with a negative bias
  (`-1.0`) plus a small entropy bonus.

The 500-step growth regression now has 1.4-1.9 *expected* depth (and at
least two executed passes); the log prints both numbers as
`loops expected/executed`.  A purely content-retrieval task can still drive the
halting probability high after the minimum, which is why the floor exists.

## 3. Progressive Neural Expansion

**Triggers.**  After `min_steps_before_growth` and a `growth_cooldown`, growth is
allowed when the loss is plateaued over `plateau_window` steps
(`|mean(first half) - mean(second half)| <= plateau_tol * |mean|`) **and** the
EMA of the fast-weight update norm exceeds `surprise_threshold`.  Width and depth
alternate (`growth_mode` can force one).  Each successful event performs a warm
LR restart.

**Width (`widen_model`).**  Every matrix grows Net2Wider-style: new input
columns are zero, new hidden output rows are muP-random
(`std = 1/sqrt(fan_in)`), new embedding columns and positional dimensions are
zero, and `lm_head`/head-expansion input columns are zero.  Growable RMSNorms
normalise only over their creation width and pad new weights with 1.  `W_fast`
is zero-padded.  All old coordinates are untouched, so the logits are preserved:
the regression test measures **5.96e-07** max absolute delta for `32 -> 48`.

**Depth (`add_layer`).**  A new `TTTMLPBlock` is inserted before the loop core
with both residual gates at zero.  The logits are bit-identical (delta `0.0`)
while both new alpha gates receive non-zero gradients on the first step.

**Optimizer.**  `DynamicAdamW` keeps the same `nn.Parameter` objects (`set_`
growth, not re-creation) and pads `exp_avg` / `exp_avg_sq` / step state, so
AdamW history survives widening.  Per-matrix learning rates obey muP:
`lr = base_lr * ref_width / d_model`; norms use `0.5x`; gates use `base_lr` with
no weight decay.

**VRAM watchdog.**  Every `vram_check_every` steps it compares allocated memory
with `vram_freeze_fraction` (default 0.75) of `min(total, vram_budget_gb)`.
Above the threshold it freezes the oldest unfrozen block, optionally casts it to
fp16/bf16, drops its AdamW state, and (with `--offload-frozen`) moves it to CPU
in float32.  At most `max_frozen_layers` blocks are frozen.  Offloaded prefixes
run under `no_grad`, which cuts their input gradient - a deliberate memory /
stability trade-off.

## 4. Controlled self-feedback

Every `self_feedback_every` steps the model samples a rollout from a code-ish
prompt with the current fast state.  The rollout is accepted only if:

* the critic `mean(score) >= critic_threshold` (default 0.9), and
* `verify_trajectory` passes: printable ratio >= 92%, balanced `()[]{}` and no
  unclosed brackets, no degenerate 3-gram repetition.

Only then is a **separate** cross-entropy update run on the generated tail
(prompt targets masked, loss weight `self_feedback_weight=0.25`, same grad clip
and schedule).  Rejected rollouts never touch the weights; both the score and
the rejection reason are written to `run_summary.json`.

---

## Training loop

`SyntheticLogicStream` emits a contiguous byte stream of small Python-like
programs with random arithmetic traces.  `HFStreamingTextStream` streams a
HuggingFace dataset, byte-encodes each document and falls back to the synthetic
stream on any import/network/gating error.  Windows overlap by one token
(`stride = seq_len`), and the fast state is carried from window to window
(`state_reset_every=0` means forever; set it to reset periodically).

Each step: autocast forward -> CE + `ponder_weight * ponder` +
`critic_weight * critic_loss` -> backward -> global grad clip -> AdamW ->
scheduler -> optional VRAM check -> optional PNE growth -> periodic telemetry /
checkpoint -> optional gated self-feedback.

The schedule is linear warmup followed by a cosine cycle (`min_lr_ratio=0.05`)
with an SGDR-style doubling cycle and an explicit **warm restart on every growth
event**.  Telemetry records:

`loss`, `lm_loss`, `ponder_loss`, `critic_loss`, `param_count`,
`trainable_params`, `current_dim`, `num_layers`, `avg_loop_steps`,
`loop_executed`, `halt_probability`, `fast_weight_norm`, `fast_update_norm`,
`surprise_ema`, `grad_norm`, `lr_factor`, `vram_gb`, `vram_fraction`,
`tokens_seen`, `growth_events`, `accepted_self_feedback`, `wall_time`.

---

## Verification

`python test_growth_stability.py` currently reports **8/8 passed** on both
`torch 2.15.0+cpu` and `torch 2.11.0+cu128` (Python 3.14):

* width growth: logit delta **5.96e-07** (`< 1e-5`), parameter identity and
  AdamW moment padding preserved, post-growth backward/step works;
* depth growth: logit delta **0.0**, both new alpha gates get non-zero grads and
  take a non-zero update;
* muP `1/width` scaling after widening;
* fast weights detached, finite, and inside the Frobenius budget over repeated
  carried forwards;
* verifier / scheduler unit checks;
* **500 continuous streaming steps** with two width growths and one depth growth:
  no NaNs, finite positive losses, `avg_loop_steps in [1, K_max]`,
  `|W_fast|/sqrt(D) <= 1`, final `d_model=64`, 3 layers;
* gated self-feedback: an accepted rollout changes weights, a strict-threshold
  rejection leaves every weight untouched;
* frozen fp16 / CPU-offloaded blocks: forward/backward, no grads, optimizer
  state dropped.

### Measured on an RTX 4050 Laptop (6 GB)

These are real runs of the default recipe (4 layers / `d_model=256`, byte
vocab), with the PNE plan enabled:

| Run | Steps | Tokens | Wall time | Throughput | Final model | VRAM (torch allocated) |
| --- | --- | --- | --- | --- | --- | --- |
| smoke, batch 2 | 20 | 10,240 | 2.0 s | 5.1k tok/s | 256 / 4 | 0.08 GB |
| full, batch 2 | 2,000 | 1.02 M | 168 s | 6.1k tok/s | 768 / 7, 35.2 M | 0.59 GB |
| full, batch 16 | 2,000 | 8.19 M | 384 s | 21.3k tok/s | 768 / 7, 35.2 M | 0.84 GB |

Base-width batch scaling (30 steps each): batch 8 = 29k tok/s, batch 16 =
56k tok/s, batch 32 = 70k tok/s.  The default batch 2 leaves the GPU at
~16% utilization; the model is small and launch-bound.  On the 6 GB card,
batch 32 is the practical ceiling: it reaches ~5.7 GB once the model is
512-wide / 6 layers, so growth beyond that needs **batch 16** (or batch 8
with offload).  At batch 16, 2,000 steps took 6.4 min including six growth
events (256->384->512->768 and 4->5->6->7 layers); 10k steps should be
~30-40 min and 100k steps ~5-6 h at this size.

Loss fell from 6.33 to 1.70 (batch 2) / 1.78 (batch 16) on the synthetic
byte stream, `||W_fast||/sqrt(D)` stayed at 0.95-0.99, and no step produced
a NaN.  `avg_loop_steps` collapsed from ~1.5-2.8 to 1.0, so the looped core
is barely used on this simple corpus (the ponder cost favours early halting).
The curve is next-byte statistics, not reasoning: see the head-to-head
comparison below, where a same-size vanilla transformer reaches 0.233.

The strict self-feedback gate accepted **0** rollouts in these short runs:
critic scores were 0.34-0.74 against the 0.9 threshold, and some rollouts
failed bracket checks.  That is the intended conservative behaviour; the
accepted-update path itself is covered by the regression test.

Note: a 2.8 GB CUDA wheel is required on a CPU-only install.  `torch
2.11.0+cu128` was used here; the main PyTorch S3 endpoint downloads much
faster than the `download-r2` mirror (18 MB/s vs 0.15 MB/s in this test).

### Sampling a checkpoint

`sample.py` replays the growth events recorded in the checkpoint, so the
grown architecture is rebuilt exactly before the weights are loaded:

```powershell
python sample.py                        # interactive
python sample.py --prompt "def fib(n):" --max-new-tokens 120
python sample.py --prompt-file p.txt --temperature 0.2 --top-k 20 --continuation-only
```

The tokenizer is byte-level, so any UTF-8 text is a valid prompt.

### Head-to-head: what the mechanisms actually buy

All runs are 2,000 steps, batch 16, same byte stream, same optimiser budget,
on the RTX 4050.  The reference is `baseline.py`, a 3.74 M-parameter vanilla
causal transformer (4 layers, `d=256`, 4 heads).  The TTT model is 3.81 M
parameters at base width, so this is a like-for-like comparison.

| Task | Model | Gate init | Loss (all bytes) | Answer CE | Answer acc | Time |
| --- | --- | --- | --- | --- | --- | --- |
| synthetic code | vanilla transformer | - | **0.233** | - | - | 21 s |
| synthetic code | TTT + loop + PNE | 0.0 | 1.790 | - | - | 121 s |
| synthetic code | TTT + loop + PNE | 0.2 | 1.771 | - | - | 120 s |
| in-context copy | vanilla transformer | - | 0.204 | **0.001** | **100.0 %** | 17 s |
| in-context copy | TTT + loop + PNE | 0.0 | 0.593 | 3.364 | 3.4 % | 87 s |
| in-context copy | TTT + loop + PNE | 0.2 | 1.979 | 3.837 | 0.6 % | 87 s |
| in-context copy, next-token TTT target | TTT + loop + PNE | 0.0 | 0.592 | 3.365 | 2.9 % | 87 s |
| in-context copy, next-token TTT target | TTT + loop + PNE | 0.2 | 1.389 | 3.598 | 0.4 % | 87 s |

The copy task (`--dataset memory`) is `= ---- !VALUE ---- ?VALUE`: the answer
is the 8-byte value seen ~40 positions earlier and nowhere else.  Chance is
3.8 % / 3.26 nats.  The transformer solves it perfectly; the TTT model does
not retrieve at all.  That is the crisp result behind every loss number below.

**Why the gates stay closed.**  The zero-init gate writes `x + alpha *
branch(x)` with `alpha = 0`, so at step 0 the branch's own weights receive
*exactly zero* gradient - only `alpha` does.  Its gradient is the correlation
between a random projection and the task gradient, which is near zero, so the
branch never becomes useful enough to justify opening.  Measured after 2,000
steps: `ttt.alpha` is 0.003-0.02 with zero init, and 0.13-0.30 with
`--alpha-init 0.2`.  So the cold-start effect is real - and opening the gates
does **not** fix the model: synthetic loss moves 1.790 -> 1.771 (1 %), and on
the copy task the active branch makes things much worse (1.979 vs 0.593).
The closed gate is a *symptom*: the network has no use for the branch.

**The binding constraint is sequence mixing, not capacity.**  The copy task
needs content-based retrieval from ~40 positions back.  The TTT layer is a
linear associative memory (`W = sum v k^T`, read `W q`), the loop core is
token-wise by construction, and there is no attention anywhere.  A linear map
cannot implement a lookup when the query context differs from the stored key.
Growing 3.81 M -> 35.2 M parameters changed the loss by 0.011 (1.790 ->
1.778): PNE added parameters, not a new circuit.

**The loop collapses** from ~1.5 to 1.0 expected steps.  The ponder cost
rewards halting and the shared block adds nothing, so `K_max=3` depth is
never used.

**The next-token TTT target did not rescue it.**  `--ttt-next-target` changes
the inner label from the current token's value to the next position's (the
TTT-Linear next-token objective).  Copy accuracy stays at chance (2.9 %), and
synthetic loss is unchanged (1.772), so the failure is not just the inner
objective.

**What would change the result** (not implemented):

1. add a causal attention (or short causal convolution) mixer alongside the
   TTT layer - a hybrid, not a pure fast-weight model;
2. replace the linear read-out with a delta-rule / gated linear attention
   memory that supports key-based retrieval;
3. evaluate on associative recall (`key -> value` with the key repeated),
   where a fast-weight memory is the right prior, rather than exact copying.

The self-feedback loop was never fed anything in these runs: its gate requires
critic score >= 0.9 and every rollout scored 0.34-0.74, so self-training never
ran.  The stability machinery (bounded `||W_fast||`, zero-init gates, growth
exactness) is exercised and passing; the *learning* claims do not survive a
like-for-like baseline.

## Notes and limits

* AMP is CUDA-only (`bf16` by default, `fp16` with a GradScaler); CPU runs fp32.
* Byte-level tokenisation keeps the demo dependency-free; a BPE tokenizer can be
  dropped into the dataset layer if its vocab matches `ModelConfig.vocab_size`.
* The critic is trained on teacher-forced argmax correctness; its score is a
  calibrated filter, not a guarantee of semantic quality.  Early in training
  most rollouts are rejected, which is the intended conservative behaviour.
* Checkpoints are plain `torch.save` dictionaries (model, optimizer, config,
  events); there is no automatic resume loop, load the state dicts manually.
* The positional encoding width stays at its creation size; new coordinates get
  zero positional signal and learn their own role.
* This is a research-scale reference implementation, not a benchmark-tuned LM.
