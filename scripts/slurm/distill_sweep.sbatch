#!/bin/bash
#SBATCH --job-name=distill_sweep
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/distill_sweep_%j.out
#SBATCH --error=logs/distill_sweep_%j.err
# Workstream 3: T x alpha distillation sweep (9 runs of 30 epochs at 224 px on one A100).
# NOT submitted by any agent. Submit manually with: sbatch scripts/slurm/distill_sweep.sbatch
set -euo pipefail

# --- module loads (adjust to the cluster's module names) ---
# module purge
# module load python/3.11          # placeholder
# module load cuda/12.4            # placeholder
# source "$HOME/venvs/semdefect/bin/activate"   # placeholder

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs results
export PYTHONPATH="src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

CONFIG="${CONFIG:-configs/distill_effb0.yaml}"
TEACHER_CKPT="${TEACHER_CKPT:-results/teacher_dinov2/best.pt}"
SPLIT_FILE="${SPLIT_FILE:-data/splits_seed42.json}"
TEMPERATURES="${TEMPERATURES:-2,4,8}"
ALPHAS="${ALPHAS:-0.5,0.7,0.9}"

echo "== distill sweep =="
echo "config:       $CONFIG"
echo "teacher ckpt: $TEACHER_CKPT"
echo "split file:   $SPLIT_FILE"
echo "temperatures: $TEMPERATURES"
echo "alphas:       $ALPHAS"
echo "--- config file ---"
cat "$CONFIG"
echo "-------------------"
nvidia-smi || true

python -m semdefect.distill.train \
  --config "$CONFIG" \
  --teacher-ckpt "$TEACHER_CKPT" \
  --split-file "$SPLIT_FILE" \
  --sweep --temperatures "$TEMPERATURES" --alphas "$ALPHAS" \
  --set num_workers="${SLURM_CPUS_PER_TASK:-8}" "$@"

echo "sweep summary:"
cat "results/$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_name'])" "$CONFIG")/sweep_summary.csv"
