#!/bin/bash
#SBATCH --job-name=sem_teacher_prof
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=a100_1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# NOT submitted by any agent. Submit by hand: sbatch scripts/slurm/teacher_profile.sbatch
set -euo pipefail

# adjust to Greene: module load cuda/12.x python/...
# module purge
# module load cuda/12.4.1 python/intel/3.10
# source "$HOME/venvs/semdefect/bin/activate"

MODEL="${MODEL:-dinov2_vitb14}"
CHECKPOINT="${CHECKPOINT:-results/teacher_dinov2_224/best.pt}"
BATCH="${BATCH:-32}"
IMG_SIZES="${IMG_SIZES:-224 518}"    # add 1022 once memory at 518 is known
DTYPE="${DTYPE:-fp32}"               # fp32 eager is the baseline for the midpoint report

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs results
export PYTHONPATH="src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$SCRATCH/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "== model=$MODEL checkpoint=$CHECKPOINT batch=$BATCH img_sizes=$IMG_SIZES dtype=$DTYPE"
nvidia-smi || true

CKPT_ARG=()
if [[ -f "$CHECKPOINT" ]]; then CKPT_ARG=(--checkpoint "$CHECKPOINT"); else echo "no checkpoint at $CHECKPOINT, profiling pretrained backbone"; fi

for IMG in $IMG_SIZES; do
  OUT="results/teacher_profile_${MODEL}_${IMG}_${DTYPE}"
  echo "== profiling img_size=$IMG -> $OUT"
  python -m semdefect.teacher.profile --model "$MODEL" "${CKPT_ARG[@]}" \
    --batch-size "$BATCH" --img-size "$IMG" --dtype "$DTYPE" --steps 50 --warmup 10 --out "$OUT"
done
echo "== the script above prints the nsys command line; run it by hand if a timeline is needed"
echo "== done at $(date)"
