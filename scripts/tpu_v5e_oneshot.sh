#!/usr/bin/env bash
# One-shot TPU v5e-1 launcher: bootstrap, hardware check, full smoke, train.
#
# Foreground (keep the SSH/tmux session alive):
#   bash scripts/tpu_v5e_oneshot.sh
#
# Detached (recommended for a Jupyter/SSH cell; returns after the smoke test):
#   DETACH=1 bash scripts/tpu_v5e_oneshot.sh
#
# Resume without repeating the full smoke test:
#   SKIP_SMOKE=1 DETACH=1 bash scripts/tpu_v5e_oneshot.sh
set -euo pipefail

cd "$(dirname "$0")/.."
export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false
export TF_CPP_MIN_LOG_LEVEL=${TF_CPP_MIN_LOG_LEVEL:-2}

OUT_DIR=${OUT_DIR:-runs/125m_tpu_v5e}
ONESHOT_LOG=${ONESHOT_LOG:-$OUT_DIR/oneshot.log}
mkdir -p "$OUT_DIR"
# Keep a single log for setup + smoke; training writes its own train.log.
exec > >(tee -a "$ONESHOT_LOG") 2>&1

echo "[oneshot] start $(date -u +%Y-%m-%dT%H:%M:%SZ)"

PYTHON=${PYTHON:-python3}
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c "import torch_xla" >/dev/null 2>&1; then
  echo "[oneshot] bootstrapping venv (torch 2.5.1 + torch_xla 2.5.1)"
  PYTHON="$PYTHON" bash scripts/tpu_v5e_bootstrap.sh
else
  echo "[oneshot] existing venv has torch_xla; skipping install"
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python - <<'PY'
import os
import torch
import torch_xla
import torch_xla.core.xla_model as xm
os.environ.setdefault("PJRT_DEVICE", "TPU")
dev = xm.xla_device()
hw = xm.xla_device_hw(dev)
print(f"[oneshot] device={dev} hardware={hw} bf16={torch.tensor([1.0], device=dev, dtype=torch.bfloat16).dtype}")
assert str(dev).startswith("xla")
PY

if [ "${SKIP_SMOKE:-0}" = "1" ]; then
  echo "[oneshot] SKIP_SMOKE=1: skipping full model smoke"
else
  echo "[oneshot] running full 126M smoke (first XLA compile can take minutes)"
  python scripts/smoke_tpu_v5e.py --full
fi

if [ "${DETACH:-0}" = "1" ]; then
  echo "[oneshot] launching training detached"
  nohup bash scripts/run_tpu_v5e.sh >"$OUT_DIR/launcher.log" 2>&1 &
  echo $! >"$OUT_DIR/train.pid"
  echo "[oneshot] pid=$(cat "$OUT_DIR/train.pid")"
  echo "[oneshot] monitor: tail -f $OUT_DIR/train.log"
  echo "[oneshot] stop:    kill \$(cat $OUT_DIR/train.pid)"
  exit 0
fi

echo "[oneshot] starting training in the foreground"
exec bash scripts/run_tpu_v5e.sh