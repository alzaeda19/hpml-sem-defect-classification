#!/bin/bash
#SBATCH --job-name=semdefect_quant_export_trt
#SBATCH --account=ece_gy_9143_b-2026fa
# UNVERIFIED PLACEHOLDER partition: sbatch rejects this value on purpose. Verify on a Greene login node
# (sinfo -o "%P %G %a"; sacctmgr show assoc user=$USER format=account,partition) and set it by hand.
#SBATCH --partition=UNVERIFIED_SET_ME
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Workstream 4: labelled quantization + export + TensorRT engines, all under results/export_effb0/.
#   1. calibration_ids.json        fixed, class-stratified, TRAIN split only (seeded), hashed in provenance
#   2. student_fp32.onnx           label fp32
#   3. student_qdq_ptq.onnx        label ptq_calibrated (fake quant calibrated, 0 training steps)
#   4. qat_trained/best.pt         label qat_trained  (N steps, stated loss, val macro_f1_4 selection)
#   5. fp32_control/best.pt        label fp32_control (same N, loss, lr, batch order; no quant)
#   6. student_qdq_qat.onnx        from qat_trained/best.pt
#   7. eval/<stem>_val/metrics.json   ONNX Runtime accuracy on VAL (CPU EP: accuracy only, not speed)
#   8. *.engine                    trtexec: b64 engines (min 1, opt 64, max 64) and b1 engines (1/1/1)
# The test split is not read anywhere in this script.
# NOT submitted by any agent. Submit by hand: sbatch scripts/slurm/quant_export_trt.sbatch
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

# ---------------------------------------------------------------------------------------
# Config (override with environment variables: VAR=value sbatch ...)
# ---------------------------------------------------------------------------------------
STUDENT_CKPT="${STUDENT_CKPT:-results/distill_effb0/best.pt}"     # semdefect.common.paths.STUDENT_CKPT
CSV="${CSV:-data_real/carinthia/data/carinthia.csv}"               # paths.REAL_CSV
ROOT="${ROOT:-data_real/carinthia}"                                # paths.REAL_DATA_ROOT (contains data/)
SPLIT_FILE="${SPLIT_FILE:-splits/carinthia_seed42.json}"           # paths.SPLIT_FILE
EXPORT_DIR="${EXPORT_DIR:-results/export_effb0}"                   # paths.EXPORT_DIR
IMG_SIZE="${IMG_SIZE:-224}"
SEED="${SEED:-42}"
N_CALIB="${N_CALIB:-512}"
QAT_STEPS="${QAT_STEPS:-500}"           # same N for qat-train and fp32-control
QAT_LR="${QAT_LR:-1e-4}"
QAT_BATCH="${QAT_BATCH:-32}"
QAT_EVAL_EVERY="${QAT_EVAL_EVERY:-50}"
QAT_LOSS="${QAT_LOSS:-ce}"              # ce | ce+kd (ce+kd also needs TEACHER_CKPT)
TEACHER_CKPT="${TEACHER_CKPT:-results/teacher_dinov2_224/best.pt}"
DEVICE="${DEVICE:-cuda}"

echo "== quant_export_trt job=${SLURM_JOB_ID:-local} host=$(hostname) date=$(date -Is)"
echo "== git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "STUDENT_CKPT=$STUDENT_CKPT CSV=$CSV ROOT=$ROOT SPLIT_FILE=$SPLIT_FILE EXPORT_DIR=$EXPORT_DIR"
echo "IMG_SIZE=$IMG_SIZE SEED=$SEED N_CALIB=$N_CALIB QAT_STEPS=$QAT_STEPS QAT_LR=$QAT_LR QAT_BATCH=$QAT_BATCH"
echo "QAT_EVAL_EVERY=$QAT_EVAL_EVERY QAT_LOSS=$QAT_LOSS DEVICE=$DEVICE"
for f in "$STUDENT_CKPT" "$CSV" "$SPLIT_FILE"; do
  [[ -f "$f" ]] || { echo "error: required input not found: $f" >&2; exit 2; }
done
mkdir -p "$EXPORT_DIR/trt_logs"
nvidia-smi || true

# ---------------------------------------------------------------------------------------
# Environment. Default: NGC TensorRT container with an ext3 overlay holding the Python env.
# Pull once on a login node (network): singularity pull docker://nvcr.io/nvidia/tensorrt:24.08-py3
# Set USE_CONTAINER=0 to use a host env instead (module load ... ; source venv; trtexec on PATH).
# ---------------------------------------------------------------------------------------
USE_CONTAINER="${USE_CONTAINER:-1}"
SIF="${SIF:-${SCRATCH:-$HOME}/containers/tensorrt_24.08-py3.sif}"
OVERLAY="${OVERLAY:-${SCRATCH:-$HOME}/overlay-semdefect.ext3}"
py() {
  if [[ "$USE_CONTAINER" == 1 ]]; then
    singularity exec --nv --overlay "${OVERLAY}:ro" "$SIF" /bin/bash -c \
      'source /ext3/env.sh && cd "$0" && PYTHONPATH=src OMP_NUM_THREADS='"${SLURM_CPUS_PER_TASK:-8}"' python "$@"' "$PWD" "$@"
  else
    PYTHONPATH=src python "$@"
  fi
}
trt() {
  if [[ "$USE_CONTAINER" == 1 ]]; then
    singularity exec --nv "$SIF" /usr/src/tensorrt/bin/trtexec "$@"
  else
    trtexec "$@"
  fi
}

DATA=(--student-ckpt "$STUDENT_CKPT" --csv "$CSV" --root "$ROOT" --split-file "$SPLIT_FILE"
      --export-dir "$EXPORT_DIR" --img-size "$IMG_SIZE" --seed "$SEED" --n-calib "$N_CALIB")
FT=(--steps "$QAT_STEPS" --lr "$QAT_LR" --batch-size "$QAT_BATCH" --eval-every "$QAT_EVAL_EVERY"
    --loss "$QAT_LOSS" --device "$DEVICE")
[[ "$QAT_LOSS" == "ce+kd" ]] && FT+=(--teacher-ckpt "$TEACHER_CKPT")

# ---------------------------------------------------------------------------------------
# 1-6. Labelled export / training steps (python -m semdefect.quant.cli)
# ---------------------------------------------------------------------------------------
echo "== calib-ids";    py -m semdefect.quant.cli calib-ids "${DATA[@]}"
echo "== export-fp32";  py -m semdefect.quant.cli export-fp32 --student-ckpt "$STUDENT_CKPT" --export-dir "$EXPORT_DIR" --img-size "$IMG_SIZE"
echo "== ptq-export";   py -m semdefect.quant.cli ptq-export "${DATA[@]}" --device "$DEVICE"
echo "== qat-train";    py -m semdefect.quant.cli qat-train "${DATA[@]}" "${FT[@]}"
echo "== fp32-control"; py -m semdefect.quant.cli fp32-control "${DATA[@]}" "${FT[@]}"
echo "== qat-export";   py -m semdefect.quant.cli qat-export --export-dir "$EXPORT_DIR"

# ---------------------------------------------------------------------------------------
# 7. Accuracy of the exported graphs on VAL (ONNX Runtime CPU EP: accuracy, not speed)
# ---------------------------------------------------------------------------------------
for pair in fp32:student_fp32.onnx ptq_calibrated:student_qdq_ptq.onnx qat_trained:student_qdq_qat.onnx; do
  label="${pair%%:*}"; onnx="${pair#*:}"
  echo "== eval_onnx $label (val)"
  py scripts/eval_onnx.py --onnx "$EXPORT_DIR/$onnx" --csv "$CSV" --root "$ROOT" --split-file "$SPLIT_FILE" \
     --split val --label "$label"
done

# ---------------------------------------------------------------------------------------
# 8. TensorRT engines. Commands come from semdefect.quant.export.canonical_engines (single source of
#    truth for names and profiles). Every build is attempted; the job exits 1 if any build failed.
# ---------------------------------------------------------------------------------------
py -m semdefect.quant.cli trt-commands --export-dir "$EXPORT_DIR" --img-size "$IMG_SIZE" > "$EXPORT_DIR/trt_commands.txt"
cat "$EXPORT_DIR/trt_commands.txt"
FAILED=()
while IFS= read -r line; do
  [[ -z "$line" ]] && continue
  eval "set -- $line"       # our own shlex-quoted output; first word is "trtexec"
  shift
  engine="$(printf '%s\n' "$@" | sed -n 's/^--saveEngine=//p')"
  name="$(basename "$engine" .engine)"
  echo "== trtexec $name"
  if trt "$@" --exportTimes="$EXPORT_DIR/trt_logs/${name}_times.json" > "$EXPORT_DIR/trt_logs/${name}.log" 2>&1; then
    echo "   ok: $engine"
  else
    echo "   FAILED: $engine (see $EXPORT_DIR/trt_logs/${name}.log)" >&2
    FAILED+=("$name")
  fi
done < "$EXPORT_DIR/trt_commands.txt"

ls -la "$EXPORT_DIR"
if (( ${#FAILED[@]} )); then
  echo "== engine builds FAILED: ${FAILED[*]}; record the trtexec error in docs/EXPORT_FEASIBILITY.md" >&2
  exit 1
fi
echo "== done $(date -Is): every engine built; record the outcome in docs/EXPORT_FEASIBILITY.md"
