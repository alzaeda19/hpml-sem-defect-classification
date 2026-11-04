#!/bin/bash
#SBATCH --job-name=sem_teacher_ft
#SBATCH --account=ece_gy_9143_b-2026fa
# UNVERIFIED PLACEHOLDER partition: sbatch rejects this value on purpose. Verify on a Greene login node
# (sinfo -o "%P %G %a"; sacctmgr show assoc user=$USER format=account,partition) and set it by hand.
#SBATCH --partition=UNVERIFIED_SET_ME
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# NOT submitted by any agent. Submit by hand: sbatch scripts/slurm/teacher_finetune.sbatch
# BEFORE sbatch: run `mkdir -p logs` from the repo root. The #SBATCH --output/--error paths under logs/
# are opened by Slurm at submit/start time, before this script runs, so the mkdir below is too late.
# Submit from the repo root (the directory holding pyproject.toml); the guard below exits 2 otherwise.
set -euo pipefail

# adjust to Greene: module load cuda/12.x python/...
# module purge
# module load cuda/12.4.1 python/intel/3.10
# source "$HOME/venvs/semdefect/bin/activate"   # or: singularity exec --nv ... bash -c "..."

CONFIG="${CONFIG:-configs/teacher_dinov2.yaml}"
EXTRA_SET="${EXTRA_SET:-}"   # e.g. EXTRA_SET="--set train.epochs=5 --set run_name=t5"; add --eval-test only for the final evaluation
# Output: results/teacher_dinov2_224/{best.pt,metrics.json,provenance.json} (run_name in the config)

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml in $(pwd))" >&2
  exit 2
fi
mkdir -p logs results
export PYTHONPATH="src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_cache}"       # DINOv2 weights; pre-download on a login node
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"           # compute nodes may have no outbound network
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "== config: $CONFIG  extra: $EXTRA_SET"
echo "== git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
cat "$CONFIG"
nvidia-smi || true

# shellcheck disable=SC2086
python -m semdefect.teacher.train --config "$CONFIG" $EXTRA_SET
echo "== done at $(date)"
