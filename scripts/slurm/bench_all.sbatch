#!/bin/bash
#SBATCH --job-name=semdefect_bench_all
#SBATCH --account=ece_gy_9143_b-2026fa
# UNVERIFIED PLACEHOLDER partition: sbatch rejects this value on purpose. Verify on a Greene login node
# (sinfo -o "%P %G %a"; sacctmgr show assoc user=$USER format=account,partition) and set it by hand.
#SBATCH --partition=UNVERIFIED_SET_ME
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Workstream 5: full benchmark sweep on one A100, canonical inputs (semdefect.common.paths):
#   teacher results/teacher_dinov2_224/best.pt, student results/distill_effb0/best.pt,
#   ONNX / engines results/export_effb0/ (from scripts/slurm/quant_export_trt.sbatch).
# Every run executes; the job exits 1 at the end if ANY REQUIRED run failed (missing input, backend
# unavailable, GPU provider not active, every batch size failed). Optional runs are listed explicitly.
# Parity: primary on real VAL images, N(0,1) noise only as a secondary diagnostic (parity.json).
# One memory scope for every row (MEM_SCOPE, default nvml_process); TF32 explicit (TF32, default off).
# NOT submitted by any agent. Submit by hand: sbatch scripts/slurm/bench_all.sbatch
# BEFORE sbatch: run `mkdir -p logs` from the repo root. The #SBATCH --output/--error paths under logs/
# are opened by Slurm at submit/start time, before this script runs, so the mkdir below is too late.
# Submit from the repo root (the directory holding pyproject.toml); the guard below exits 2 otherwise.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml in $(pwd))" >&2
  exit 2
fi
mkdir -p logs results

# ---- environment (same container as quant_export_trt.sbatch; USE_CONTAINER=0 for a host env) ----
USE_CONTAINER="${USE_CONTAINER:-1}"
SIF="${SIF:-${SCRATCH:-$HOME}/containers/tensorrt_24.08-py3.sif}"     # needs onnxruntime-gpu, tensorrt, pynvml in the overlay
OVERLAY="${OVERLAY:-${SCRATCH:-$HOME}/overlay-semdefect.ext3}"
py() {
  if [[ "$USE_CONTAINER" == 1 ]]; then
    singularity exec --nv --overlay "${OVERLAY}:ro" "$SIF" /bin/bash -c \
      'source /ext3/env.sh && cd "$0" && PYTHONPATH=src OMP_NUM_THREADS='"${SLURM_CPUS_PER_TASK:-8}"' python "$@"' "$PWD" "$@"
  else
    PYTHONPATH=src OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" python "$@"
  fi
}

# ---- config -------------------------------------------------------------------------------------
OUT_ROOT="${OUT_ROOT:-results/bench_$(date +%Y%m%d_%H%M)}"
BATCHES="${BATCHES:-1,2,4,8,16,32,64}"
IMG_SIZE="${IMG_SIZE:-224}"
WARMUP="${WARMUP:-20}"
ITERS="${ITERS:-100}"
SEED="${SEED:-0}"
TF32="${TF32:-off}"
MEM_SCOPE="${MEM_SCOPE:-nvml_process}"     # one scope for every row; torch_allocator if NVML cannot see the process
TEACHER_NAME="${TEACHER_NAME:-dinov2_vitb14}"
TEACHER_CKPT="${TEACHER_CKPT:-results/teacher_dinov2_224/best.pt}"
STUDENT_NAME="${STUDENT_NAME:-efficientnet_b0}"
STUDENT_CKPT="${STUDENT_CKPT:-results/distill_effb0/best.pt}"
EXPORT_DIR="${EXPORT_DIR:-results/export_effb0}"
CSV="${CSV:-data_real/carinthia/data/carinthia.csv}"
ROOT="${ROOT:-data_real/carinthia}"
SPLIT_FILE="${SPLIT_FILE:-splits/carinthia_seed42.json}"
OPTIONAL_RUNS="${OPTIONAL_RUNS:-student_compile_maxautotune student_ort_trt_ep student_trt_fp32_b64 student_trt_fp32_b1}"

mkdir -p "$OUT_ROOT"
echo "== bench_all $(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "   out=$OUT_ROOT batches=$BATCHES img=$IMG_SIZE warmup=$WARMUP iters=$ITERS seed=$SEED tf32=$TF32 mem_scope=$MEM_SCOPE"
echo "   teacher=$TEACHER_NAME $TEACHER_CKPT student=$STUDENT_NAME $STUDENT_CKPT export=$EXPORT_DIR"
echo "   parity data: csv=$CSV root=$ROOT split=$SPLIT_FILE (val)"
echo "   optional runs: $OPTIONAL_RUNS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
git rev-parse HEAD 2>/dev/null | tee "$OUT_ROOT/git_commit.txt" || true

COMMON=(--img-size "$IMG_SIZE" --warmup "$WARMUP" --iters "$ITERS" --seed "$SEED" --tf32 "$TF32"
        --memory-scope "$MEM_SCOPE" --device cuda --results-root "$OUT_ROOT")
STUDENT=(--model-kind student --model-name "$STUDENT_NAME" --ckpt "$STUDENT_CKPT")
PARITY=(--parity-against-eager --parity-csv "$CSV" --parity-root "$ROOT" --parity-split-file "$SPLIT_FILE"
        --parity-split val --parity-n 64)
INT8_PARITY=(--parity-atol 1e9 --parity-min-top1 0)   # INT8: logits not comparable; report agreement only
FAILED_REQUIRED=(); FAILED_OPTIONAL=()

run() {  # run <name> <harness args...>; required unless <name> is in OPTIONAL_RUNS
  local name="$1"; shift
  local kind=required; [[ " $OPTIONAL_RUNS " == *" $name "* ]] && kind=optional
  echo "---- [$name] ($kind) python -m semdefect.bench.harness --run-name $name $*"
  local rc=0
  py -m semdefect.bench.harness --run-name "$name" "$@" "${COMMON[@]}" || rc=$?
  if (( rc == 0 )); then
    echo "---- [$name] ok"
  elif [[ $kind == required ]]; then
    echo "---- [$name] REQUIRED run FAILED (exit $rc)" >&2; FAILED_REQUIRED+=("$name")
  else
    echo "---- [$name] optional run failed (exit $rc)" >&2; FAILED_OPTIONAL+=("$name")
  fi
}

# Teacher baseline (row 1) and student eager fp32 (reference for every parity check)
run teacher_eager_fp32 --backend eager --model-kind teacher --model-name "$TEACHER_NAME" --ckpt "$TEACHER_CKPT" \
    --batch-sizes "$BATCHES" --precision fp32
run student_eager_fp32 --backend eager "${STUDENT[@]}" --batch-sizes "$BATCHES" --precision fp32
run student_eager_bf16 --backend eager "${STUDENT[@]}" --batch-sizes "$BATCHES" --precision bf16 --channels-last \
    "${PARITY[@]}" --parity-atol 0.1 --parity-min-top1 0.99
run student_compile_default --backend compile "${STUDENT[@]}" --batch-sizes "$BATCHES" --compile-mode default "${PARITY[@]}"
run student_compile_maxautotune --backend compile "${STUDENT[@]}" --batch-sizes "$BATCHES" --compile-mode max-autotune "${PARITY[@]}"
# ONNX Runtime (fails closed if the CUDA / TensorRT EP is not the active provider)
run student_ort_cuda --backend ort "${STUDENT[@]}" --onnx "$EXPORT_DIR/student_fp32.onnx" --batch-sizes "$BATCHES" \
    --providers CUDAExecutionProvider "${PARITY[@]}"
run student_ort_trt_ep --backend ort "${STUDENT[@]}" --onnx "$EXPORT_DIR/student_fp32.onnx" --batch-sizes "$BATCHES" \
    --providers TensorrtExecutionProvider,CUDAExecutionProvider "${PARITY[@]}" --parity-atol 0.1 --parity-min-top1 0.99
# Native TensorRT engines (UNTESTED runner; parity mandatory). b64 engines take the sweep, b1 engines batch 1.
for prec in fp32 fp16 int8_ptq int8_qat; do
  label="${prec%%_*}"
  extra=(); case "$prec" in
    fp32) extra=(--parity-atol 1e-2) ;;
    fp16) extra=(--parity-atol 0.1 --parity-min-top1 0.99) ;;
    int8*) extra=("${INT8_PARITY[@]}") ;;
  esac
  run "student_trt_${prec}_b64" --backend trt "${STUDENT[@]}" --engine "$EXPORT_DIR/student_${prec}_b64.engine" \
      --precision "$label" --batch-sizes "$BATCHES" "${PARITY[@]}" "${extra[@]}"
  run "student_trt_${prec}_b1" --backend trt "${STUDENT[@]}" --engine "$EXPORT_DIR/student_${prec}_b1.engine" \
      --precision "$label" --batch-sizes 1 "${PARITY[@]}" --parity-batch-size 1 "${extra[@]}"
done

# Merge every bench.csv into one table (header once) for the report
py - "$OUT_ROOT" <<'EOF'
import csv, sys
from pathlib import Path
root = Path(sys.argv[1]); rows = []; header = None
for p in sorted(root.glob("*/bench.csv")):
    with open(p, newline="") as f:
        r = csv.DictReader(f); header = header or r.fieldnames
        for row in r:
            row["notes"] = f"run={p.parent.name}; " + row["notes"]; rows.append(row)
if header:
    with open(root / "bench_all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header); w.writeheader(); w.writerows(rows)
print(f"merged {len(rows)} rows into {root / 'bench_all.csv'}")
EOF

echo "== optional runs failed: ${FAILED_OPTIONAL[*]:-none}"
if (( ${#FAILED_REQUIRED[@]} )); then
  echo "== REQUIRED runs failed: ${FAILED_REQUIRED[*]}" >&2
  exit 1
fi
echo "== bench_all done $(date -Is): every required run succeeded"
