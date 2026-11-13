#!/usr/bin/env bash
# Check that everything the teacher fine-tune needs is in place BEFORE spending A100 time.
# Read-only: it never edits files, submits jobs or downloads anything.
#
# Usage (from the repo root, with the project environment active):
#   bash scripts/greene/preflight.sh            # full check, includes an offline DINOv2 load (~30 s)
#   bash scripts/greene/preflight.sh --quick    # skip the DINOv2 load
#
# Exit code: 0 if every check passes (warnings allowed), 1 if any check fails.
set -uo pipefail

QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1

ROOT="${DATA_ROOT:-data_real/carinthia}"
CSV="$ROOT/data/carinthia.csv"
SPLIT="splits/carinthia_seed42.json"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_cache}"

fails=0
warns=0
pass() { printf '  \033[32mPASS\033[0m  %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; fails=$((fails + 1)); }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$1"; warns=$((warns + 1)); }

if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml here)" >&2
  exit 2
fi
PY="${PYTHON:-python}"

echo "== environment"
if "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  pass "python $("$PY" -c 'import platform; print(platform.python_version())') (>= 3.10)"
else
  fail "python >= 3.10 required (pyproject requires-python); found $("$PY" --version 2>&1)"
fi
if out=$("$PY" -c 'import semdefect, torch, timm; print(torch.__version__, timm.__version__)' 2>&1); then
  pass "semdefect, torch, timm import (torch/timm: $out)"
else
  fail "cannot import semdefect/torch/timm: run pip install -e \".[export,dev]\" ($(tail -1 <<<"$out"))"
fi
if "$PY" -c 'import onnx, onnxruntime' 2>/dev/null; then
  pass "onnx + onnxruntime import"
else
  warn "onnx/onnxruntime missing: needed later for export and bench, not for the teacher"
fi

echo "== slurm"
if [[ "${INTERACTIVE:-0}" == 1 ]]; then
  # Open OnDemand / Jupyter terminal already on a GPU node: nothing is submitted with sbatch.
  warn "INTERACTIVE=1: sbatch partition and logs/ checks skipped (running directly in a GPU session)"
else
  if grep -q "UNVERIFIED_SET_ME" scripts/slurm/*.sbatch; then
    fail "partition placeholder still set: bash scripts/greene/set_partition.sh <partition>"
  else
    pass "partition set: $(grep -h '^#SBATCH --partition=' scripts/slurm/*.sbatch | sort -u | sed 's/#SBATCH --partition=//' | tr '\n' ' ')"
  fi
  if command -v sbatch >/dev/null 2>&1; then
    pass "sbatch available"
  else
    warn "sbatch not on PATH (fine on a laptop; required on Greene)"
  fi
  if [[ -d logs ]]; then
    pass "logs/ exists"
  else
    fail "logs/ missing: run make slurm-prep (sbatch opens logs/... at submit time)"
  fi
fi

echo "== data"
if [[ -f "$CSV" ]]; then
  # The split file records the sha256 of the CSV it was built from; a mismatch means a different dataset.
  if out=$("$PY" - "$CSV" "$SPLIT" <<'PY' 2>&1
import hashlib, json, sys
csv, split = sys.argv[1], sys.argv[2]
want = json.load(open(split))["source_csv_sha256"]
got = hashlib.sha256(open(csv, "rb").read()).hexdigest()
print(got[:12])
sys.exit(0 if got == want else 1)
PY
  ); then
    pass "$CSV matches the CSV the split was built from (sha256 $out...)"
  else
    fail "$CSV sha256 does not match source_csv_sha256 in $SPLIT ($out)"
  fi
  if out=$("$PY" - "$CSV" "$ROOT" "$SPLIT" <<'PY' 2>&1
import json, os, sys
from semdefect.data.dataset import read_csv_rows
csv, root, split = sys.argv[1], sys.argv[2], sys.argv[3]
path_of = {r["file_name"]: r["image_path"] for r in read_csv_rows(csv)}
s = json.load(open(split))
names = s["train"] + s["val"] + s["test"]
missing = [n for n in names if n not in path_of or not os.path.isfile(os.path.join(root, path_of[n]))]
print(f"{len(names) - len(missing)}/{len(names)} split images on disk")
sys.exit(0 if not missing else 1)
PY
  ); then
    pass "$out"
  else
    fail "$(tail -1 <<<"$out") (image_path in the CSV is relative to $ROOT)"
  fi
else
  fail "$CSV not found: bash scripts/greene/fetch_data.sh"
fi

echo "== DINOv2 weights (HF_HOME=$HF_HOME)"
if (( QUICK )); then
  warn "skipped (--quick)"
elif HF_HUB_OFFLINE=1 "$PY" -c "import timm; timm.create_model('vit_base_patch14_dinov2', pretrained=True)" >/dev/null 2>&1; then
  pass "vit_base_patch14_dinov2 loads with HF_HUB_OFFLINE=1"
else
  fail "DINOv2 not cached for offline use: bash scripts/greene/cache_dinov2.sh (on a login node)"
fi

echo "== repo"
commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
if [[ -z "$(git status --porcelain --untracked-files=no 2>/dev/null)" ]]; then
  pass "git commit $commit, no uncommitted tracked changes"
else
  warn "git commit $commit has uncommitted tracked changes (provenance.json will record dirty=true)"
fi
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  pass "GPU visible: $(nvidia-smi -L | head -1)"
else
  warn "no GPU visible here (expected on a login node; the job gets one)"
fi

echo
if (( fails )); then
  echo "preflight: $fails failed, $warns warnings. Fix the FAIL lines before sbatch."
  exit 1
fi
echo "preflight: all checks passed ($warns warnings). Next:"
echo "  EXTRA_SET=\"--set train.epochs=1 --set run_name=teacher_gpu_smoke\" sbatch scripts/slurm/teacher_finetune.sbatch"
