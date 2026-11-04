#!/bin/bash
#SBATCH --job-name=distill_sweep
#SBATCH --account=ece_gy_9143_b-2026fa
# UNVERIFIED PLACEHOLDER partition: sbatch rejects this value on purpose. Verify on a Greene login node
# (sinfo -o "%P %G %a"; sacctmgr show assoc user=$USER format=account,partition) and set it by hand.
#SBATCH --partition=UNVERIFIED_SET_ME
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/distill_sweep_%j.out
#SBATCH --error=logs/distill_sweep_%j.err
# Workstream 3: T x alpha distillation sweep (9 runs of 30 epochs at 224 px on one A100).
# NOT submitted by any agent. Submit manually with: sbatch scripts/slurm/distill_sweep.sbatch
# BEFORE sbatch: run `mkdir -p logs` from the repo root. The #SBATCH --output/--error paths under logs/
# are opened by Slurm at submit/start time, before this script runs, so the mkdir below is too late.
# Submit from the repo root (the directory holding pyproject.toml); the guard below exits 2 otherwise.
set -euo pipefail

# --- module loads (adjust to the cluster's module names) ---
# module purge
# module load python/3.11          # placeholder
# module load cuda/12.4            # placeholder
# source "$HOME/venvs/semdefect/bin/activate"   # placeholder

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml in $(pwd))" >&2
  exit 2
fi
mkdir -p logs results
export PYTHONPATH="src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_cache}"       # timm student weights; pre-download on a login node
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"           # compute nodes may have no outbound network
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

CONFIG="${CONFIG:-configs/distill_effb0.yaml}"
TEACHER_CKPT="${TEACHER_CKPT:-results/teacher_dinov2_224/best.pt}"   # written by teacher_finetune.sbatch
SPLIT_FILE="${SPLIT_FILE:-splits/carinthia_seed42.json}"
# Sweep output: results/<run_name>/T<T>_a<alpha>/ (run_name from the config, distill_effb0 by default).
# Pairs whose metrics.json exists are skipped; pass --force as an extra argument to rerun them.
TEMPERATURES="${TEMPERATURES:-2,4,8}"
ALPHAS="${ALPHAS:-0.5,0.7,0.9}"

echo "== distill sweep =="
echo "== git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "config:       $CONFIG"
echo "teacher ckpt: $TEACHER_CKPT"
echo "split file:   $SPLIT_FILE"
echo "temperatures: $TEMPERATURES"
echo "alphas:       $ALPHAS"
echo "--- config file ---"
cat "$CONFIG"
echo "-------------------"
nvidia-smi || true

if [[ ! -f "$TEACHER_CKPT" ]]; then
  echo "error: teacher checkpoint not found: $TEACHER_CKPT (run teacher_finetune.sbatch first)" >&2
  exit 2
fi

python -m semdefect.distill.train \
  --config "$CONFIG" \
  --teacher-ckpt "$TEACHER_CKPT" \
  --split-file "$SPLIT_FILE" \
  --sweep --temperatures "$TEMPERATURES" --alphas "$ALPHAS" \
  --set num_workers="${SLURM_CPUS_PER_TASK:-8}" "$@"

echo "sweep summary:"
cat "results/$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_name'])" "$CONFIG")/sweep_summary.csv"
