#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-frozen-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=sem-final-holdout-%j.log
set -euo pipefail
umask 077
root="${SCRATCH:?Missing Burst SCRATCH}/hpml-sem-stage-2026-11-23/frozen-eval"
py="$SCRATCH/venvs/semdefect/bin/python"
unset PYTHONPATH PYTHONOPTIMIZE
if [[ $# == 1 && $1 == --gpu-smoke ]]; then
  exec "$py" -I -B -u "$root/frozen_eval.py" --gpu-smoke --manifest "$root/freeze_manifest.json"
fi
[[ $# == 2 ]] || { echo "Two arguments required: exact approval token and reviewed SHA256." >&2; exit 2; }
exec "$py" -I -B -u "$root/frozen_eval.py" --evaluate --manifest "$root/freeze_manifest.json" \
  --approval "$1" --approved-sha256 "$2"
