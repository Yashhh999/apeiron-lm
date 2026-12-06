# Apeiron — TPU v5e-1 runbook

Target: **1× TPU v5e chip (v5e-1, 16 GB HBM)**, on-demand **$1.20/chip-hour**.

This replaces the RTX 5090 / Dataoorts path.  The training code is unchanged at
the model level; `accelerator.py` adds the XLA execution/checkpoint details.

## 1. Create the VM

```bash
gcloud compute tpus tpu-vm create apeiron-v5e \
  --zone=us-west4-a \
  --accelerator-type=v5litepod-1 \
  --version=tpu-ubuntu2204-base
```

The API name is `v5litepod-1` (one v5e chip).  If that shape is unavailable in
the chosen zone, list zones with:

```bash
gcloud compute tpus locations list
```

Billing starts when the TPU node becomes `READY`, not when training starts.

If a provider gives you a direct `HOST`/`PORT` instead of a `gcloud` project,
skip the create step and use `ssh -p PORT root@HOST` with the rest unchanged.

## 2. SSH and copy the repo

```bash
gcloud compute tpus tpu-vm ssh apeiron-v5e --zone=us-west4-a
```

From the local machine (replace `HOST`/`PORT` with the values printed by the
TPU SSH command), copy the source but not local checkpoints:

```bash
rsync -az --exclude runs --exclude .venv ./ root@HOST:~/apeiron/
```

## 3. Bootstrap

```bash
cd ~/apeiron
bash scripts/tpu_v5e_bootstrap.sh
source .venv/bin/activate
export PJRT_DEVICE=TPU
```

Use Python **3.9–3.11** (the default TPU VM image is 3.10).  This installs
`torch==2.5.1` and `torch_xla[tpu]==2.5.1` (override with
`TPU_TORCH_VERSION`/`TPU_XLA_VERSION` if the VM image requires another matched
pair) and verifies XLA bfloat16.

## 4. Smoke test

```bash
python scripts/smoke_tpu_v5e.py --full
```

The first step includes XLA compilation and can take minutes.  A healthy run
prints the 126,399,526-parameter model, finite loss, and an XLA bfloat16
forward/backward/optimizer step.  If it OOMs, use `--batch-size 4`.

To run setup, the hardware check, the full smoke, and training from one
command, use:

```bash
DETACH=1 bash scripts/tpu_v5e_oneshot.sh
# it returns after smoke; training continues in the background
tail -f runs/125m_tpu_v5e/train.log
```

With `DETACH=0` it stays in the foreground; `SKIP_SMOKE=1` skips the full
smoke for a resume.

## 5. Train in tmux

```bash
tmux new -s apeiron
bash scripts/run_tpu_v5e.sh
# detach: Ctrl-b then d
```

Defaults:

| Setting | Value |
| --- | --- |
| Model | `d_model=1024`, 7 layers, 126.4M params |
| Batch / sequence | 8 × 256 |
| Token cap | 100M (wall-clock cap wins if slower) |
| Wall-clock cap | 1.75 h |
| Rate used for telemetry | $1.20/h |
| Training cap cost | ~$2.10 |
| Setup + smoke reserve | ~$0.35 |
| Expected total | ~$2.45 of $2.74 |

The run script disables PNE growth for this budget-constrained TPU baseline
(`--no-growth`), because each XLA recompile costs time.  Growth itself remains
exercised by `test_growth_stability.py`; use `--max-layers 8` and remove
`--no-growth` only for a separate growth experiment.

`SELF_FEEDBACK_EVERY=0` is the TPU default: variable-length rollouts trigger
recompilation.  Set `SELF_FEEDBACK_EVERY=500` if you want it enabled.

## 6. Monitor and collect

```bash
tail -f runs/125m_tpu_v5e/train.log
grep -E "step|pne|vram|done" runs/125m_tpu_v5e/train.log | tail
```

Checkpoints are CPU tensors and safe to `scp`/`rsync` while the job is stopped:

```bash
rsync -az root@HOST:~/apeiron/runs/125m_tpu_v5e ./runs/
```

`final.pt` is the last saved state.  Resume on another TPU with:

```bash
python trainer_one_pass.py --device xla --resume runs/125m_tpu_v5e/final.pt \
  --dataset hf --hf-dataset roneneldan/TinyStories --strict-data \
  --d-model 1024 --layers 7 --batch-size 8 --seq-len 256 --no-growth \
  --max-hours 0.5 --out-dir runs/resume
```

## 7. Stop billing

```bash
gcloud compute tpus tpu-vm delete apeiron-v5e --zone=us-west4-a
```

Delete the TPU as soon as collection finishes.  A `READY` node bills even when
no Python process is running.

## Failure notes

* `torch_xla` import or `PJRT_DEVICE` error: source the venv and export
  `PJRT_DEVICE=TPU` in the same shell.
* XLA OOM at batch 8: rerun the smoke test with `--batch-size 4`, then set
  `BATCH_SIZE=4` for training.  The 16 GB v5e chip is the limit, not host RAM.
* A first step that appears hung is usually XLA compilation; wait for the
  `[smoke] step 1` line before concluding failure.

## Backend note

PyTorch/XLA is in maintenance/deprecation and Google now points new work at
TorchTPU (`torch.device("tpu")`).  This repo pins the last stable XLA 2.5.1
pair because the current code and checkpoint path are XLA-based.  If the TPU
image no longer accepts that pair, stop before a long run and report the
install error; moving to TorchTPU is a contained adapter, not a silent CPU
fallback.

References: [TPU v5e shapes](https://docs.cloud.google.com/tpu/docs/v5e),
[PyTorch/XLA 2.5.1 wheel](https://pypi.org/project/torch-xla/2.5.1/),
[TorchTPU](https://github.com/google-pytorch/torch_tpu).