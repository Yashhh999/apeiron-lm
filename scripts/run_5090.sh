#!/usr/bin/env bash
# 100M-token, budget-capped one-pass run for a 32 GB RTX 5090.
# Override any value from the environment, e.g.:
#   MAX_HOURS=2.3 BATCH_SIZE=8 bash scripts/run_5090.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source "${VENV_DIR:-.venv}/bin/activate"

OUT_DIR=${OUT_DIR:-runs/125m_5090}
MODEL_DIM=${MODEL_DIM:-1024}
LAYERS=${LAYERS:-7}
BATCH_SIZE=${BATCH_SIZE:-8}
SEQ_LEN=${SEQ_LEN:-256}
STEPS=${STEPS:-60000}
MAX_TOKENS=${MAX_TOKENS:-100000000}
MAX_HOURS=${MAX_HOURS:-2.55}
HOURLY_RATE=${HOURLY_RATE:-0.71}
LR=${LR:-2.5e-4}
HF_DATASET=${HF_DATASET:-roneneldan/TinyStories}
export HF_DATASET

# Avoid allocator fragmentation at batch 8 / seq 256.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT_DIR"

# Fail early if the public dataset stream is unavailable; otherwise the
# trainer would silently fall back to synthetic text and waste GPU money.
python - <<'PY'
import os
from datasets import load_dataset
name = os.environ.get('HF_DATASET', 'roneneldan/TinyStories')
ds = load_dataset(name, split='train', streaming=True)
row = next(iter(ds))
text = row.get('text', '')
assert isinstance(text, str) and len(text) > 0, 'HF stream returned no text'
print(f'[data] {name}: first row {len(text)} chars')
PY

echo "[run] model=${MODEL_DIM}x${LAYERS} batch=${BATCH_SIZE} seq=${SEQ_LEN}"
echo "[run] caps: ${MAX_TOKENS} tokens / ${MAX_HOURS} h at \$${HOURLY_RATE}/h"
echo "[run] out=${OUT_DIR}"

python trainer_one_pass.py \
  --dataset hf --hf-dataset "$HF_DATASET" --hf-split train --hf-text-column text --strict-data \
  --d-model "$MODEL_DIM" --layers "$LAYERS" --max-layers "$LAYERS" \
  --batch-size "$BATCH_SIZE" --seq-len "$SEQ_LEN" \
  --no-growth --vram-budget-gb 28 \
  --steps "$STEPS" --max-tokens "$MAX_TOKENS" --max-hours "$MAX_HOURS" \
  --hourly-rate "$HOURLY_RATE" --keep-checkpoints 3 \
  --lr "$LR" --warmup-steps 500 --alpha-init 0.1 --log-every 100 --save-every 1000 \
  --retrieval-window 256 --retrieval-alpha-init 0.1 --retrieval-scale-init 4 \
  --loop-min-steps 2 --halt-bias-init -1.0 --halt-entropy-weight 0.01 \
  --out-dir "$OUT_DIR" --no-tensorboard \
  2>&1 | tee "$OUT_DIR/train.log"