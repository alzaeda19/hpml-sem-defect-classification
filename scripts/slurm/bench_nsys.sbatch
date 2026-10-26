#!/bin/bash
#SBATCH --job-name=semdefect_bench_nsys
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/bench_nsys_%j.out
#SBATCH --error=logs/bench_nsys_%j.err
#
# Workstream 5: wrap ONE bench invocation in Nsight Systems to see kernel time vs. launch
# overhead vs. host-side gaps. Defaults profile the student eager fp32 run at batch 1 and 32
# with a short iteration count (profiling slows everything down; the numbers here are NOT
# the ones that go in the results table, only the kernel breakdown is used).
# Override with env vars, e.g. BACKEND=ort ONNX=results/export/student_fp32.onnx sbatch scripts/slurm/bench_nsys.sbatch
# Not submitted by any agent.
set -euo pipefail

module purge
module load cuda/12.4.1          # PLACEHOLDER (brings nsys)
module load cudnn/9.1.0-cuda12   # PLACEHOLDER
module load anaconda3/2024.02    # PLACEHOLDER
source activate semdefect        # PLACEHOLDER

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

DATE="$(date +%Y%m%d_%H%M)"
OUT_ROOT="results/bench_nsys_${DATE}"
BACKEND="${BACKEND:-eager}"
MODEL_KIND="${MODEL_KIND:-student}"
MODEL_NAME="${MODEL_NAME:-efficientnet_b0}"
CKPT="${CKPT:-results/distill/best.pt}"
ONNX="${ONNX:-}"
ENGINE="${ENGINE:-}"
BATCHES="${BATCHES:-1,32}"
IMG_SIZE="${IMG_SIZE:-224}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-30}"
PRECISION="${PRECISION:-fp32}"

mkdir -p logs "$OUT_ROOT"
echo "== bench_nsys $(date) host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "   backend=$BACKEND model=$MODEL_NAME ckpt=$CKPT onnx=$ONNX engine=$ENGINE batches=$BATCHES img=$IMG_SIZE"
nvidia-smi --query-gpu=name,driver_version --format=csv || true
which nsys && nsys --version

ARGS=(--backend "$BACKEND" --model-kind "$MODEL_KIND" --model-name "$MODEL_NAME" --ckpt "$CKPT"
      --batch-sizes "$BATCHES" --img-size "$IMG_SIZE" --warmup "$WARMUP" --iters "$ITERS"
      --precision "$PRECISION" --results-root "$OUT_ROOT" --run-name "${BACKEND}_profiled")
[[ -n "$ONNX" ]] && ARGS+=(--onnx "$ONNX")
[[ -n "$ENGINE" ]] && ARGS+=(--engine "$ENGINE")

nsys profile \
  --trace=cuda,nvtx,osrt \
  --stats=true \
  --force-overwrite=true \
  --output="$OUT_ROOT/${BACKEND}_${MODEL_NAME}" \
  python -m semdefect.bench.harness "${ARGS[@]}"

# Text reports for the write-up: GPU kernel summary and CUDA API summary.
nsys stats --report cuda_gpu_kern_sum --format csv --output "$OUT_ROOT/${BACKEND}_${MODEL_NAME}" \
  "$OUT_ROOT/${BACKEND}_${MODEL_NAME}.nsys-rep" || true
nsys stats --report cuda_api_sum --format csv --output "$OUT_ROOT/${BACKEND}_${MODEL_NAME}" \
  "$OUT_ROOT/${BACKEND}_${MODEL_NAME}.nsys-rep" || true

echo "== bench_nsys done $(date); report in $OUT_ROOT"
