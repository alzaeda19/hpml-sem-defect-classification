#!/usr/bin/env bash
# One-time Python environment for the project on NYU HPC. Run it in a cheap CPU session (it needs internet,
# not a GPU); the GPU session later reuses the same venv because everything lives on scratch.
#
# The project needs Python >= 3.10. If the cluster only has an older Python (e.g. 3.9), this script installs
# `uv` with the old Python and lets uv download a standalone Python 3.11 into scratch, then builds the venv on it.
# torch from PyPI is a CUDA build, so installing on a CPU node is fine.
#
# Usage (from the repo root):  bash scripts/hpc/setup_env.sh
# Afterwards, in every new terminal:  source "${SCRATCH:-$HOME}/venvs/semdefect/bin/activate"
# Knobs: PYTHON_BIN (use this interpreter), PY_VERSION (uv-managed version, default 3.11), VENV.
set -euo pipefail

if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml here)" >&2
  exit 2
fi
BASE="${SCRATCH:-$HOME}"
VENV="${VENV:-$BASE/venvs/semdefect}"
PY_VERSION="${PY_VERSION:-3.11}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BASE/.cache/pip}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$BASE/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$BASE/.uv/python}"   # on scratch so every node sees it
export UV_PYTHON_BIN_DIR="${UV_PYTHON_BIN_DIR:-$BASE/.uv/bin}"              # keep uv's python shims out of ~/.local/bin

ok_version() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }

if [[ -x "$VENV/bin/python" ]] && ok_version "$VENV/bin/python"; then
  echo "== reusing existing venv $VENV ($("$VENV/bin/python" --version 2>&1))"
else
  # 1) a system / module / conda Python >= 3.10, if there is one
  PYBIN=""
  for cand in "${PYTHON_BIN:-}" python3.12 python3.11 python3.10 python3 python; do
    [[ -n "$cand" ]] || continue
    if command -v "$cand" >/dev/null 2>&1 && ok_version "$cand"; then PYBIN="$cand"; break; fi
  done
  mkdir -p "$(dirname "$VENV")"
  if [[ -n "$PYBIN" ]]; then
    echo "== using $PYBIN ($("$PYBIN" --version 2>&1)); venv at $VENV"
    "$PYBIN" -m venv "$VENV"
  else
    # 2) only an old Python: bootstrap uv (a single binary) into scratch and let it fetch Python $PY_VERSION
    OLD=""
    for cand in python3 python; do command -v "$cand" >/dev/null 2>&1 && { OLD="$cand"; break; }; done
    if [[ -z "$OLD" ]]; then
      echo "error: no Python at all on PATH; load one (module avail python) or set PYTHON_BIN" >&2
      exit 2
    fi
    echo "== found only $("$OLD" --version 2>&1); installing uv to build a Python $PY_VERSION venv on scratch"
    UV_HOME="$BASE/.uv/tool"
    if [[ ! -x "$UV_HOME/bin/uv" ]]; then
      "$OLD" -m pip install --quiet --prefix "$UV_HOME" uv
    fi
    UV="$(ls "$UV_HOME"/bin/uv 2>/dev/null || true)"
    if [[ -z "$UV" ]]; then
      echo "error: uv install failed (no $UV_HOME/bin/uv). Alternative: a conda env with python=$PY_VERSION, then" >&2
      echo "       PYTHON_BIN=/path/to/that/python bash scripts/hpc/setup_env.sh" >&2
      exit 2
    fi
    "$UV" python install "$PY_VERSION"
    "$UV" venv --seed --python "$PY_VERSION" "$VENV"     # --seed puts pip in the venv
  fi
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
echo "== venv python: $(python --version 2>&1) at $(command -v python)"
python -m pip install --upgrade pip
python -m pip install -e ".[export,dev]" nvidia-ml-py

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| GPU visible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
else:
    print("note: no GPU visible. Expected in a CPU session; the GPU session checks again (stage 'check').\n"
          "If this happens in the A100 session while nvidia-smi shows a GPU, the torch CUDA build is newer than\n"
          "the driver: pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121")
PY
echo "== done. In each new terminal: source \"$VENV/bin/activate\""
