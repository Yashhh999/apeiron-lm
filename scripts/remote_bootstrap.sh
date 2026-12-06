#!/usr/bin/env bash
# Bootstrap a fresh Linux GPU box for the Apeiron 5090 run.
# Run from the repository root after copying the code there:
#   bash scripts/remote_bootstrap.sh
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
VENV_DIR=${VENV_DIR:-.venv}
TORCH_VERSION=${TORCH_VERSION:-2.11.0}
CUDA_INDEX=${CUDA_INDEX:-https://download.pytorch.org/whl/cu128}

cd "$(dirname "$0")/.."

echo "[bootstrap] pwd=$(pwd)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[bootstrap] nvidia-smi missing; install the NVIDIA driver first" >&2
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

# Install the CUDA 12.8 build explicitly.  A plain 'pip install torch' may
# resolve to a CPU wheel or an older CUDA build that lacks sm_120.
python -m pip install "torch==${TORCH_VERSION}" --index-url "$CUDA_INDEX"
python -m pip install -r requirements.txt

python - <<'PY'
import torch
print('[verify] torch', torch.__version__)
print('[verify] cuda available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit('CUDA not available in this PyTorch build')
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print('[verify] gpu:', name, 'capability:', cap)
print('[verify] bf16 supported:', torch.cuda.is_bf16_supported())
if cap[0] < 12:
    print('[verify] warning: this is not a Blackwell/5090 (sm_120) GPU')
x = torch.randn(1024, 1024, device='cuda', dtype=torch.bfloat16)
y = (x @ x).float().mean()
assert torch.isfinite(y), 'bf16 matmul produced non-finite output'
print('[verify] bf16 matmul ok:', float(y))
PY

python scripts/smoke_5090.py
echo "[bootstrap] done; activate with: source $VENV_DIR/bin/activate"