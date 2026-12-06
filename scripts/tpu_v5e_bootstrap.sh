#!/usr/bin/env bash
# Bootstrap a fresh single-chip TPU v5e VM for Apeiron.
# Run from the repository root: bash scripts/tpu_v5e_bootstrap.sh
#
# The VM needs a TPU runtime (libtpu) and a matching torch_xla wheel.  This
# script deliberately creates a local venv instead of mutating the system
# Python, so the TPU image can be discarded cleanly after the run.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
VENV_DIR=${VENV_DIR:-.venv}

export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "[bootstrap] $PYTHON not found" >&2
  exit 1
fi

# torch_xla 2.5.1 ships cp39/cp310/cp311 wheels only.
PY_TAG=$("$PYTHON" -c "import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")")
case "$PY_TAG" in
  3.9|3.10|3.11) ;;
  *)
    echo "[bootstrap] Python $PY_TAG is unsupported by torch_xla 2.5.1 (need 3.9-3.11)" >&2
    echo "[bootstrap] use: PYTHON=python3.11 bash scripts/tpu_v5e_bootstrap.sh" >&2
    exit 1
    ;;
esac

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON" -m venv "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools

# TPU v5e is supported by the 2.5.x PyTorch/XLA line.  Pin both sides: a
# mismatched torch/torch_xla pair is the most common TPU setup failure.
TPU_TORCH_VERSION=${TPU_TORCH_VERSION:-2.5.1}
TPU_XLA_VERSION=${TPU_XLA_VERSION:-2.5.1}
# Install the CPU torch wheel first; the TPU runtime supplies the accelerator.
# The CPU index no longer lists 2.5.1, but the wheel is still hosted there.
# Fall back to PyPI (CUDA wheel) only if that exact direct URL is unavailable.
TORCH_TAG="cp${PY_TAG/./}"
TORCH_CPU_WHEEL="https://download.pytorch.org/whl/cpu/torch-${TPU_TORCH_VERSION}%2Bcpu-${TORCH_TAG}-${TORCH_TAG}-linux_x86_64.whl"
if ! python -m pip install "$TORCH_CPU_WHEEL"; then
  echo "[bootstrap] direct CPU wheel unavailable; falling back to PyPI torch" >&2
  python -m pip install "torch==${TPU_TORCH_VERSION}"
fi
python -m pip install "torch_xla[tpu]==${TPU_XLA_VERSION}" \
  -f https://storage.googleapis.com/libtpu-releases/index.html

# Dataset + upload dependencies.  Keep these unpinned except for the
# libraries that change streaming semantics.
python -m pip install "numpy<2" "datasets>=2.20" "huggingface_hub>=0.23" transformers

python - <<'PY'
import os
import torch
import torch_xla
import torch_xla.core.xla_model as xm

os.environ.setdefault("PJRT_DEVICE", "TPU")
dev = xm.xla_device()
print(f"[verify] torch={torch.__version__} torch_xla={torch_xla.__version__}")
print(f"[verify] device={dev} hardware={xm.xla_device_hw(dev)}")
assert str(dev).startswith("xla")
assert torch.tensor([1.0], device=dev, dtype=torch.bfloat16).dtype == torch.bfloat16
print("[verify] XLA bfloat16: ok")
PY

echo "[bootstrap] done. Next:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  export PJRT_DEVICE=TPU"
echo "  python scripts/smoke_tpu_v5e.py --full"