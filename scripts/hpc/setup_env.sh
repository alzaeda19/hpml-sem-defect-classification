#!/usr/bin/env bash
# One-time Python environment for the project on NYU HPC (run in the Jupyter / Open OnDemand terminal).
# Creates a venv on scratch (home quota is small), installs the package with a CUDA build of torch, and checks
# that torch sees the GPU.
#
# Usage (from the repo root):  bash scripts/hpc/setup_env.sh
# Afterwards, in every new terminal:  source "${SCRATCH:-$HOME}/venvs/semdefect/bin/activate"
set -euo pipefail

if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml here)" >&2
  exit 2
fi
BASE="${SCRATCH:-$HOME}"
VENV="${VENV:-$BASE/venvs/semdefect}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BASE/.cache/pip}"

# Find a Python >= 3.10 (pyproject requires it).
PYBIN=""
for cand in "${PYTHON_BIN:-}" python3.12 python3.11 python3.10 python3 python; do
  [[ -n "$cand" ]] || continue
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PYBIN="$cand"; break
  fi
done
if [[ -z "$PYBIN" ]]; then
  echo "error: no Python >= 3.10 found. Load one (e.g. 'module avail python' / a conda env) or set PYTHON_BIN." >&2
  exit 2
fi
echo "== using $PYBIN ($("$PYBIN" --version 2>&1)); venv at $VENV"

if [[ ! -x "$VENV/bin/python" ]]; then
  mkdir -p "$(dirname "$VENV")"
  "$PYBIN" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e ".[export,dev]" nvidia-ml-py

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| GPU visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("WARNING: torch cannot see a GPU. Either this terminal is not on a GPU node, or the torch CUDA build is "
          "newer than the node's driver: check `nvidia-smi` and reinstall torch from the matching index, e.g.\n"
          "  pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121")
PY
echo "== done. In each new terminal: source \"$VENV/bin/activate\""
