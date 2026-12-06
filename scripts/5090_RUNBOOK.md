# Apeiron — RTX 5090 runbook

> Superseded by `scripts/TPU_V5E_RUNBOOK.md` after the Dataoorts access issue.
> Kept as the GPU fallback.

Target: **1× RTX 5090 (32 GB, sm_120)**, $0.71/h, hard budget **$2.74**.
Safe plan: **100M tokens**, 126M parameters, `batch=8`, `seq=256`, stop at
**2.55 h** (~$1.81) so there is headroom for setup, upload and a short overrun.

## 1. Local side

```bash
python test_growth_stability.py
HF_TOKEN=... python scripts/upload_to_hf.py
```

The HF repo is private: <https://huggingface.co/Yashhh999/Apeiron>.

## 2. Copy the code to the box

```bash
# from the local repo root; replace host/port with the provider values
scp -P PORT -r config.py model.py layers scripts trainer_one_pass.py \
    sample.py baseline.py eval_memory.py test_growth_stability.py \
    requirements.txt README.md root@HOST:~/apeiron/
ssh -p PORT root@HOST
cd ~/apeiron
bash scripts/remote_bootstrap.sh
```

`remote_bootstrap.sh` installs `torch==2.11.0` from the cu128 wheel index,
verifies `sm_120`, bf16, and runs the smoke test.  Do not use a generic
`pip install torch`; CPU-only wheels are a common failure on new GPUs.

## 3. Full-size smoke test (before paying for training)

```bash
source .venv/bin/activate
python scripts/smoke_5090.py --full
```

This builds the real 126M model and performs one batch-8/seq-256
forward+backward.  It must report finite loss and peak VRAM well under 32 GB.

## 4. Start the capped run

```bash
tmux new -s apeiron
bash scripts/run_5090.sh
# detach: Ctrl-b then d
```

The script refuses to start if the TinyStories stream is unavailable (it
would otherwise fall back to synthetic data).  It caps by **both** tokens
and wall-clock hours and prints an estimated dollar cost every log line.

Monitor from another SSH session:

```bash
tail -f ~/apeiron/runs/125m_5090/train.log
nvidia-smi
```

## 5. Stop / collect

`SIGINT` or `SIGTERM` triggers a graceful checkpoint and summary.  At the
token/time cap the trainer does the same.  Copy back:

```bash
scp -P PORT -r root@HOST:~/apeiron/runs/125m_5090 ./runs/
```

Then `sample.py` can load `final.pt` without the original CLI flags because
the growth history and config are stored in the checkpoint.

## Budget

| item | value |
| --- | --- |
| GPU | 1× RTX 5090, 32 GB |
| rate | $0.71/h |
| balance | $2.74 |
| max wall time | 3h52m |
| planned training | 2.55 h ≈ $1.81 |
| setup + smoke + copy | ~20 min ≈ $0.24 |
| remaining buffer | ~$0.69 |

## Resume

If the box survives and you have credit, resume from the latest checkpoint:

```bash
python trainer_one_pass.py --dataset hf --hf-dataset roneneldan/TinyStories \
  --resume runs/125m_5090/checkpoint_step_XXXX.pt --out-dir runs/125m_5090_resume \
  --max-hours 1.0 --hourly-rate 0.71 --steps 60000 --max-tokens 100000000
```

Use the **same** architecture flags as the original run when resuming; growth
events are replayed from the checkpoint.