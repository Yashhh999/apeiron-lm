#!/usr/bin/env bash
# Budget-capped one-pass run for a single TPU v5e chip (v5e-1, 16 GB HBM).
#
# On-demand v5e-1 is $1.20/chip-hour.  The defaults reserve ~$0.40 for
# setup/smoke/collection under a $2.74 budget.  If using DWS flex ($0.60/h)
# or a credit, override MAX_HOURS / MAX_TOKENS / HOURLY_RATE.
#
# Run from the repository root after tpu_v5e_bootstrap.sh:
#   source .venv/bin/activate && bash scripts/run_tpu_v5e.sh
# On Colab there is no venv (system packages are used); pass VENV_DIR= to skip
# the activation step instead:
#   VENV_DIR= python -m pip install ... && VENV_DIR= bash scripts/run_tpu_v5e.sh
set -euo pipefail

cd "$(dirname "$0")/.."
VENV_DIR=${VENV_DIR-.venv}
if [ -n "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
fi

export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}
# Colab ships torch-tpu, which auto-loads as a torch device backend and breaks
# import torch under a down-pinned torch.  Autoload off by default.
export TORCH_DEVICE_BACKEND_AUTOLOAD=${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}

OUT_DIR=${OUT_DIR:-runs/125m_tpu_v5e}
MODEL_DIM=${MODEL_DIM:-1024}
LAYERS=${LAYERS:-7}
BATCH_SIZE=${BATCH_SIZE:-8}
SEQ_LEN=${SEQ_LEN:-256}
STEPS=${STEPS:-60000}
MAX_TOKENS=${MAX_TOKENS:-100000000}
MAX_HOURS=${MAX_HOURS:-1.75}
HOURLY_RATE=${HOURLY_RATE:-1.20}
LR=${LR:-2.5e-4}
SELF_FEEDBACK_EVERY=${SELF_FEEDBACK_EVERY:-0}
HF_DATASET=${HF_DATASET:-roneneldan/TinyStories}
export HF_DATASET
mkdir -p "$OUT_DIR"

# Refuse to burn TPU time on a silent synthetic-data fallback.
echo "[run] preflight: checking HF stream ${HF_DATASET}"
python - <<'PY'
import os
from datasets import load_dataset
name = os.environ.get("HF_DATASET", "roneneldan/TinyStories")
ds = load_dataset(name, split="train", streaming=True)
row = next(iter(ds))
text = row.get("text", "")
assert isinstance(text, str) and len(text) > 0, "HF stream returned no text"
print(f"[data] {name}: first row {len(text)} chars")
PY

echo "[run] TPU v5e-1 | model=${MODEL_DIM}x${LAYERS} batch=${BATCH_SIZE} seq=${SEQ_LEN}"
echo "[run] caps: ${MAX_TOKENS} tokens / ${MAX_HOURS} h at \$${HOURLY_RATE}/h"
echo "[run] out=${OUT_DIR} self-feedback=${SELF_FEEDBACK_EVERY}"

python trainer_one_pass.py \
  --device xla \
  --dataset hf --hf-dataset "$HF_DATASET" --hf-split train --hf-text-column text --strict-data \
  --d-model "$MODEL_DIM" --layers "$LAYERS" --max-layers "$LAYERS" \
  --batch-size "$BATCH_SIZE" --seq-len "$SEQ_LEN" \
  --no-growth --vram-budget-gb 14 \
  --steps "$STEPS" --max-tokens "$MAX_TOKENS" --max-hours "$MAX_HOURS" \
  --hourly-rate "$HOURLY_RATE" --keep-checkpoints 2 \
  --lr "$LR" --warmup-steps 500 --alpha-init 0.1 --log-every 100 --save-every 1000 \
  --retrieval-window 256 --retrieval-alpha-init 0.1 --retrieval-scale-init 4 \
  --loop-min-steps 2 --halt-bias-init -1.0 --halt-entropy-weight 0.01 \
  --self-feedback-every "$SELF_FEEDBACK_EVERY" \
  --out-dir "$OUT_DIR" --no-tensorboard \
  2>&1 | tee "$OUT_DIR/train.log"