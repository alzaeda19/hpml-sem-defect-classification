#!/bin/bash
#SBATCH --job-name=semdefect_bench_nsys
#SBATCH --account=ece_gy_9143_b-2026fa
# UNVERIFIED PLACEHOLDER partition: sbatch rejects this value on purpose. Verify on a Greene login node
# (sinfo -o "%P %G %a"; sacctmgr show assoc user=$USER format=account,partition) and set it by hand.
#SBATCH --partition=UNVERIFIED_SET_ME
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Workstream 5: wrap ONE bench invocation in Nsight Systems (kernel time vs launch overhead). Latencies
# from a profiled run are NOT reported; only the kernel breakdown is used.
# Override with env vars, e.g.
#   BACKEND=trt ENGINE=results/export_effb0/student_fp16_b64.engine sbatch scripts/slurm/bench_nsys.sbatch
# NOT submitted by any agent. Submit by hand: sbatch scripts/slurm/bench_nsys.sbatch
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

# Host environment with nsys on PATH (placeholders; confirm names with `module avail`):
# module purge; module load cuda/12.4.1; source "$HOME/venvs/semdefect/bin/activate"
export PYTHONPATH="src:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

OUT_ROOT="${OUT_ROOT:-results/bench_nsys_$(date +%Y%m%d_%H%M)}"
BACKEND="${BACKEND:-eager}"
MODEL_KIND="${MODEL_KIND:-student}"
MODEL_NAME="${MODEL_NAME:-efficientnet_b0}"
CKPT="${CKPT:-results/distill_effb0/best.pt}"
ONNX="${ONNX:-}"          # e.g. results/export_effb0/student_fp32.onnx
ENGINE="${ENGINE:-}"      # e.g. results/export_effb0/student_fp16_b64.engine
BATCHES="${BATCHES:-1,32}"
IMG_SIZE="${IMG_SIZE:-224}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-30}"
PRECISION="${PRECISION:-fp32}"
TF32="${TF32:-off}"
MEM_SCOPE="${MEM_SCOPE:-torch_allocator}"

mkdir -p "$OUT_ROOT"
echo "== bench_nsys $(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "   backend=$BACKEND model=$MODEL_NAME ckpt=$CKPT onnx=$ONNX engine=$ENGINE batches=$BATCHES img=$IMG_SIZE tf32=$TF32"
nvidia-smi --query-gpu=name,driver_version --format=csv || true
which nsys && nsys --version

ARGS=(--backend "$BACKEND" --model-kind "$MODEL_KIND" --model-name "$MODEL_NAME" --ckpt "$CKPT"
      --batch-sizes "$BATCHES" --img-size "$IMG_SIZE" --warmup "$WARMUP" --iters "$ITERS" --device cuda
      --precision "$PRECISION" --tf32 "$TF32" --memory-scope "$MEM_SCOPE"
      --results-root "$OUT_ROOT" --run-name "${BACKEND}_profiled")
[[ -n "$ONNX" ]] && ARGS+=(--onnx "$ONNX")
[[ -n "$ENGINE" ]] && ARGS+=(--engine "$ENGINE")

REP="$OUT_ROOT/${BACKEND}_${MODEL_NAME}"
nsys profile --trace=cuda,nvtx,osrt --stats=true --force-overwrite=true --output="$REP" \
  python -m semdefect.bench.harness "${ARGS[@]}"
# The harness exits nonzero on missing inputs / unavailable backends; double-check it produced rows.
[[ -f "$OUT_ROOT/${BACKEND}_profiled/bench.csv" ]] || { echo "error: profiled run wrote no bench.csv" >&2; exit 1; }

nsys stats --report cuda_gpu_kern_sum --format csv --output "$REP" "$REP.nsys-rep" || true
nsys stats --report cuda_api_sum --format csv --output "$REP" "$REP.nsys-rep" || true
echo "== bench_nsys done $(date -Is); report in $OUT_ROOT"
