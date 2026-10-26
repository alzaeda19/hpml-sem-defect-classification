#!/bin/bash
#SBATCH --job-name=semdefect_quant_export_trt
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/quant_export_trt_%j.out
#SBATCH --error=logs/quant_export_trt_%j.err
#
# Workstream 4: export the student to ONNX (fp32 and Q/DQ) and build TensorRT engines
# for fp32 / fp16 / int8 with trtexec. NOT submitted by any agent. Run by hand on Greene:
#   sbatch scripts/slurm/quant_export_trt.sbatch
#
# Everything below `set -euo pipefail` aborts on the first failure, so a failed int8
# build leaves the fp32 / fp16 results in the log. Record the outcome (success or the
# exact error) in docs/EXPORT_FEASIBILITY.md either way.
set -euo pipefail

# ---------------------------------------------------------------------------------------
# Config (override with environment variables: VAR=value sbatch ...)
# ---------------------------------------------------------------------------------------
CKPT="${CKPT:-results/distill_student/best.pt}"            # WS3 student checkpoint
STUDENT="${STUDENT:-efficientnet_b0}"                        # semdefect.distill.build_student name
IMG_SIZE="${IMG_SIZE:-224}"
SPLIT_FILE="${SPLIT_FILE:-results/splits/seed42.json}"
CSV="${CSV:-data/carinthia/carinthia.csv}"
ROOT="${ROOT:-data/carinthia}"
OUT_DIR="${OUT_DIR:-results/quant_export_${SLURM_JOB_ID:-local}}"
MIN_BATCH="${MIN_BATCH:-1}"; OPT_BATCH="${OPT_BATCH:-8}"; MAX_BATCH="${MAX_BATCH:-32}"
CALIB_BATCHES="${CALIB_BATCHES:-32}"

echo "== config =="
echo "CKPT=$CKPT STUDENT=$STUDENT IMG_SIZE=$IMG_SIZE SPLIT_FILE=$SPLIT_FILE OUT_DIR=$OUT_DIR"
echo "batches min/opt/max=$MIN_BATCH/$OPT_BATCH/$MAX_BATCH CALIB_BATCHES=$CALIB_BATCHES"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} date=$(date -Is)"
mkdir -p "$OUT_DIR" logs

# ---------------------------------------------------------------------------------------
# Environment. Pick ONE of the two options and delete the other.
# ---------------------------------------------------------------------------------------
# Option A: Greene modules (check names with `module avail cuda tensorrt`).
# module purge
# module load cuda/12.4.1            # placeholder, confirm version on Greene
# module load tensorrt/10.x           # placeholder, confirm version on Greene
# module load python/intel/3.8.6      # or your conda env
# source "$HOME/.venvs/semdefect/bin/activate"
# TRTEXEC="${TRTEXEC:-trtexec}"
# run_py() { python "$@"; }
#
# Option B: Singularity container with TensorRT (recommended; NVIDIA NGC image via
# Greene's overlay workflow, see https://sites.google.com/nyu.edu/nyu-hpc/hpc-systems/greene/software/singularity-with-miniconda).
# Pull once on a login node (network): singularity pull docker://nvcr.io/nvidia/tensorrt:24.08-py3
SIF="${SIF:-$SCRATCH/containers/tensorrt_24.08-py3.sif}"
OVERLAY="${OVERLAY:-$SCRATCH/overlay-semdefect.ext3}"
RUN="singularity exec --nv --overlay ${OVERLAY}:ro ${SIF}"
TRTEXEC="$RUN /usr/src/tensorrt/bin/trtexec"
run_py() { $RUN /bin/bash -c "source /ext3/env.sh && python $*"; }

export PYTHONPATH="${PYTHONPATH:-}:$PWD/src"
nvidia-smi || true

# ---------------------------------------------------------------------------------------
# 1. Export: fp32 ONNX and Q/DQ ONNX (fake-quant path, calibrated on train images)
# ---------------------------------------------------------------------------------------
cat > "$OUT_DIR/export_student.py" <<EOF
import json, torch
from semdefect.common import seed_everything
seed_everything(42)
from semdefect.distill import build_student
from semdefect.data import CarinthiaDataset
from semdefect.quant import export_onnx, insert_fake_quant, calibrate_fake_quant, onnxruntime_providers

model = build_student("$STUDENT", num_classes=6)
state = torch.load("$CKPT", map_location="cpu")
model.load_state_dict(state.get("model", state))
model.eval()

ds = CarinthiaDataset("$CSV", "$ROOT", split_file="$SPLIT_FILE", split="train")
loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, num_workers=2)

fp32 = export_onnx(model, $IMG_SIZE, "$OUT_DIR/student_fp32.onnx", opset=17, dynamic_batch=True)
fq = insert_fake_quant(model)
calib = calibrate_fake_quant(fq, loader, max_batches=$CALIB_BATCHES)
qdq = export_onnx(fq.eval(), $IMG_SIZE, "$OUT_DIR/student_qdq.onnx", opset=17, dynamic_batch=True)
json.dump({"fp32": fp32.as_dict(), "qdq": qdq.as_dict(), "calib": calib,
           "ort_providers": onnxruntime_providers()}, open("$OUT_DIR/export.json", "w"), indent=2)
print("fp32:", fp32.as_dict()); print("qdq:", qdq.as_dict())
assert fp32.checker_ok and qdq.checker_ok and qdq.has_qdq
EOF
run_py "$OUT_DIR/export_student.py"

# ---------------------------------------------------------------------------------------
# 2. trtexec engines. Commands are the same strings build_trt_command() returns.
# ---------------------------------------------------------------------------------------
SHAPES="--minShapes=input:${MIN_BATCH}x3x${IMG_SIZE}x${IMG_SIZE} --optShapes=input:${OPT_BATCH}x3x${IMG_SIZE}x${IMG_SIZE} --maxShapes=input:${MAX_BATCH}x3x${IMG_SIZE}x${IMG_SIZE}"
COMMON="$SHAPES --memPoolSize=workspace:4096M --warmUp=500 --iterations=200 --verbose"

echo "== trtexec fp32 =="
$TRTEXEC --onnx="$OUT_DIR/student_fp32.onnx" --saveEngine="$OUT_DIR/student_fp32.plan" $COMMON \
  --exportTimes="$OUT_DIR/trt_fp32_times.json" 2>&1 | tee "$OUT_DIR/trt_fp32.log"

echo "== trtexec fp16 =="
$TRTEXEC --onnx="$OUT_DIR/student_fp32.onnx" --saveEngine="$OUT_DIR/student_fp16.plan" $COMMON --fp16 \
  --exportTimes="$OUT_DIR/trt_fp16_times.json" 2>&1 | tee "$OUT_DIR/trt_fp16.log"

echo "== trtexec int8 (explicit precision from Q/DQ nodes; no calibration cache) =="
$TRTEXEC --onnx="$OUT_DIR/student_qdq.onnx" --saveEngine="$OUT_DIR/student_int8_qdq.plan" $COMMON --int8 --fp16 \
  --exportTimes="$OUT_DIR/trt_int8_qdq_times.json" 2>&1 | tee "$OUT_DIR/trt_int8_qdq.log"

# Optional: implicit INT8 from the fp32 graph with a calibration cache. The cache must be
# produced first (polygraphy convert --int8 --calibration-cache ... with a data loader
# script over train images). Uncomment once $OUT_DIR/calib.cache exists.
# echo "== trtexec int8 (implicit, calibration cache) =="
# $TRTEXEC --onnx="$OUT_DIR/student_fp32.onnx" --saveEngine="$OUT_DIR/student_int8_calib.plan" $COMMON \
#   --int8 --fp16 --calib="$OUT_DIR/calib.cache" 2>&1 | tee "$OUT_DIR/trt_int8_calib.log"

echo "== done: engines and logs in $OUT_DIR =="
ls -la "$OUT_DIR"
