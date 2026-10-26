#!/bin/bash
#SBATCH --job-name=semdefect_bench_all
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bench_all_%j.out
#SBATCH --error=logs/bench_all_%j.err
#
# Workstream 5: full benchmark sweep on one A100.
#   teacher  : eager fp32                       (baseline row of the results table)
#   student  : eager fp32, eager bf16, torch.compile, ORT CUDA, ORT TensorRT EP, native TensorRT
# Every student backend is parity-checked against student eager fp32 (parity.json next to bench.csv).
# Not submitted by any agent; the owner runs `sbatch scripts/slurm/bench_all.sbatch` by hand.
set -euo pipefail

# ---- modules (placeholders; adjust to the cluster's module names) --------------------
module purge
module load cuda/12.4.1          # PLACEHOLDER
module load cudnn/9.1.0-cuda12   # PLACEHOLDER
module load tensorrt/10.3        # PLACEHOLDER, only needed for --backend trt
module load anaconda3/2024.02    # PLACEHOLDER
source activate semdefect        # PLACEHOLDER: conda env with torch, timm, onnxruntime-gpu, tensorrt

# ---- config ----------------------------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

DATE="$(date +%Y%m%d_%H%M)"
OUT_ROOT="results/bench_${DATE}"
BATCHES="${BATCHES:-1,2,4,8,16,32,64}"
IMG_SIZE="${IMG_SIZE:-224}"
WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-100}"
SEED="${SEED:-0}"

TEACHER_NAME="${TEACHER_NAME:-dinov2_vitb14}"
TEACHER_CKPT="${TEACHER_CKPT:-results/teacher/best.pt}"                 # from WS2
STUDENT_NAME="${STUDENT_NAME:-efficientnet_b0}"
STUDENT_CKPT="${STUDENT_CKPT:-results/distill/best.pt}"                 # from WS3
STUDENT_ONNX="${STUDENT_ONNX:-results/export/student_fp32.onnx}"       # from WS4
STUDENT_ENGINE="${STUDENT_ENGINE:-results/export/student_fp16.engine}" # from WS4

mkdir -p logs "$OUT_ROOT"
echo "== bench_all  $(date)  host=$(hostname)  job=${SLURM_JOB_ID:-none}"
echo "   out=$OUT_ROOT batches=$BATCHES img=$IMG_SIZE warmup=$WARMUP iters=$ITERS seed=$SEED"
echo "   teacher=$TEACHER_NAME ckpt=$TEACHER_CKPT"
echo "   student=$STUDENT_NAME ckpt=$STUDENT_CKPT onnx=$STUDENT_ONNX engine=$STUDENT_ENGINE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
git rev-parse HEAD | tee "$OUT_ROOT/git_commit.txt"

COMMON=(--batch-sizes "$BATCHES" --img-size "$IMG_SIZE" --warmup "$WARMUP" --iters "$ITERS" --seed "$SEED" --results-root "$OUT_ROOT")

run() {  # run <label> <args...>: never abort the whole sweep because one backend is missing
  local label="$1"; shift
  echo "---- [$label] python -m semdefect.bench.harness $*"
  if python -m semdefect.bench.harness "$@"; then
    echo "---- [$label] ok"
  else
    echo "---- [$label] FAILED (exit $?), continuing" >&2
  fi
}

# 1. Teacher baseline, FP32 eager
run teacher_eager_fp32 --backend eager --model-kind teacher --model-name "$TEACHER_NAME" --ckpt "$TEACHER_CKPT" \
    --precision fp32 --run-name teacher_eager_fp32 "${COMMON[@]}"

# 2. Student eager FP32 (reference for every parity check)
run student_eager_fp32 --backend eager --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" \
    --precision fp32 --run-name student_eager_fp32 "${COMMON[@]}"

# 3. Student eager BF16 autocast + channels_last
run student_eager_bf16 --backend eager --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" \
    --precision bf16 --channels-last --run-name student_eager_bf16 --parity-against-eager --parity-atol 0.1 "${COMMON[@]}"

# 4. Student torch.compile (default mode; max-autotune as a second row)
run student_compile --backend compile --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" \
    --compile-mode default --run-name student_compile_default --parity-against-eager "${COMMON[@]}"
run student_compile_mat --backend compile --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" \
    --compile-mode max-autotune --run-name student_compile_maxautotune --parity-against-eager "${COMMON[@]}"

# 5. Student ONNX Runtime, CUDA EP
run student_ort_cuda --backend ort --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" --onnx "$STUDENT_ONNX" \
    --providers CUDAExecutionProvider,CPUExecutionProvider --run-name student_ort_cuda --parity-against-eager "${COMMON[@]}"

# 6. Student ONNX Runtime, TensorRT EP (fp32 graph; TRT builds its own engine, first call is slow)
run student_ort_trt --backend ort --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" --onnx "$STUDENT_ONNX" \
    --providers TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider --run-name student_ort_trt \
    --parity-against-eager --parity-atol 0.1 "${COMMON[@]}"

# 7. Student native TensorRT engine (fp16 by default; UNTESTED path, parity is mandatory)
if [[ -f "$STUDENT_ENGINE" ]]; then
  run student_trt --backend trt --model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT" --engine "$STUDENT_ENGINE" \
      --precision fp16 --run-name student_trt_fp16 --parity-against-eager --parity-atol 0.1 "${COMMON[@]}"
else
  echo "---- [student_trt] skipped: $STUDENT_ENGINE not found"
fi

# 8. Merge every bench.csv into one table (header once) for the report
python - "$OUT_ROOT" <<'EOF'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1]); rows = []; header = None
for p in sorted(root.glob("*/bench.csv")):
    with open(p, newline="") as f:
        r = csv.DictReader(f); header = header or r.fieldnames
        for row in r:
            row["notes"] = f"run={p.parent.name}; " + row["notes"]; rows.append(row)
with open(root / "bench_all.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=header); w.writeheader(); w.writerows(rows)
print(f"merged {len(rows)} rows into {root / 'bench_all.csv'}")
EOF

echo "== bench_all done $(date)"
