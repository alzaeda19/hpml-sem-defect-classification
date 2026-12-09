#!/usr/bin/env bash
# KD-only extraction of the sem-followups-v1 worker used for Burst array 67702.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "${SEM_REPO:-$here/../..}" && pwd -P)
cd "$repo"
py=${SEM_PYTHON:-python3}
runs=${SEM_KD_RUNS:-"$repo/results/kd-handoff"}
temps=(2 4 8)
alphas=(0.5 0.7 0.9)
teacher=results/semdefect_diag_20261123_seed42_j41659_teacher/best.pt
pin=7b8a6aa406ed56c7f135c949b35459073794f64e
export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if [[ -n "${SCRATCH:-}" ]]; then
  export HF_HOME="${HF_HOME:-$SCRATCH/hf_cache}" TORCH_HOME="${TORCH_HOME:-$SCRATCH/torch_cache}"
fi

preflight() {
  git diff --quiet "$pin" -- src configs/distill_effb0.yaml || { echo "Training source/config differs from the Burst pin" >&2; return 1; }
  "$py" "$here/check.py"
}

case "${1:-plan}" in
  plan)
    printf 'cell\ttemperature\talpha\n'
    for i in {0..8}; do printf '%s\t%s\t%s\n' "$i" "${temps[i/3]}" "${alphas[i%3]}"; done ;;
  check) preflight ;;
  summary) "$py" "$here/kd_summary.py" "$runs" ;;
  run)
    i=${2:-}
    [[ "$i" =~ ^[0-8]$ ]] || { echo "Select one cell from 0 to 8" >&2; exit 2; }
    preflight
    "$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1, "Expose one CUDA GPU"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
    mkdir -p "$runs"
    # An occupied cell is preserved, including partial outputs from a failed attempt.
    out=$(cd "$runs" && pwd -P)/kd-cell-$i
    mkdir "$out" || { echo "Inspect the existing cell before retrying: $out" >&2; exit 1; }
    trap 'echo "$?" > "$out/exit-code.txt"' EXIT
    git rev-parse HEAD > "$out/source-revision.txt"
    "$py" -c 'import torch,timm,torchvision; print(torch.__version__, torchvision.__version__, timm.__version__, torch.version.cuda, torch.cuda.get_device_name())' > "$out/environment.txt"
    "$py" -u -m semdefect.distill.train --config configs/distill_effb0.yaml --teacher-ckpt "$teacher" \
      --set class_weights=null --set eval.test=false --set seed=42 --set device=cuda --set num_workers=4 \
      --set "temperature=${temps[i/3]}" --set "alpha=${alphas[i%3]}" --set "results_dir=$out" --set run_name=student 2>&1 | tee "$out/train.log" ;;
  *) echo "Usage: bash run.sh {plan|check|run INDEX|summary}" >&2; exit 2 ;;
esac
