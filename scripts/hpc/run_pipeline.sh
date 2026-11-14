#!/usr/bin/env bash
# Run the project on an NYU HPC A100 from an interactive terminal (Open OnDemand / Jupyter), stage by stage,
# with every stage logged and a summary written at the end. No sbatch needed: the terminal is already on the GPU node.
#
# Usage (from the repo root, with the project's Python environment active):
#   bash scripts/hpc/run_pipeline.sh setup           # in a cheap CPU session: data, DINOv2 weights, preflight, tests
#   bash scripts/hpc/run_pipeline.sh gpu             # then in the A100 session: GPU check + teacher baseline
#   bash scripts/hpc/run_pipeline.sh                 # part 1 = setup + gpu in one session (idle GPU during setup)
#   bash scripts/hpc/run_pipeline.sh part2           # part 2: distillation, student benchmark, PTQ vs QAT
#   bash scripts/hpc/run_pipeline.sh all             # part 1 then part 2
#   bash scripts/hpc/run_pipeline.sh teacher_bench   # any single stage (names below)
#   bash scripts/hpc/run_pipeline.sh summary         # only rebuild results/hpc_summary.md
#
# Stages, setup (CPU): data weights preflight tests
# Stages, gpu (A100):  check teacher_smoke teacher teacher_profile teacher_bench
#   (setup_env is not run by default: bash scripts/hpc/setup_env.sh once, before the first run)
# Stages, part 2: distill distill_ce student_bench quant
# Stages that already produced their output are skipped (FORCE=1 reruns them). The run stops at the first failed
# stage (STOP_ON_FAIL=0 keeps going). Logs: results/hpc_logs/<NN>_<stage>.log; status: results/hpc_logs/stages.tsv.
#
# Knobs (environment variables): NUM_WORKERS (default min(8, nproc)), QAT_STEPS (300), QAT_DEVICE (cuda),
# MEM_SCOPE (auto: nvml_process if pynvml imports, else torch_allocator), FORCE, STOP_ON_FAIL.
set -uo pipefail

if [[ ! -f pyproject.toml || ! -d src/semdefect ]]; then
  echo "error: run from the repo root (the folder with pyproject.toml)" >&2
  exit 2
fi

PY="${PYTHON:-python}"
LOG_DIR="results/hpc_logs"
mkdir -p "$LOG_DIR" logs
STATUS="$LOG_DIR/stages.tsv"
[[ -f "$STATUS" ]] || printf 'time\tstage\tstatus\tseconds\tlog\n' > "$STATUS"

export PYTHONPATH="src:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_cache}"
NPROC=$(nproc 2>/dev/null || echo 8)
NUM_WORKERS="${NUM_WORKERS:-$(( NPROC < 8 ? NPROC : 8 ))}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$NUM_WORKERS}"
QAT_STEPS="${QAT_STEPS:-300}"
QAT_DEVICE="${QAT_DEVICE:-cuda}"
FORCE="${FORCE:-0}"
STOP_ON_FAIL="${STOP_ON_FAIL:-1}"

TEACHER_CFG="configs/teacher_dinov2.yaml"
TEACHER_CKPT="results/teacher_dinov2_224/best.pt"
STUDENT_CKPT="results/distill_effb0/best.pt"
EXPORT_DIR="results/export_effb0"
BATCHES="1,2,4,8,16,32,64"

if [[ -z "${MEM_SCOPE:-}" ]]; then
  if "$PY" -c "import pynvml" 2>/dev/null; then MEM_SCOPE=nvml_process; else MEM_SCOPE=torch_allocator; fi
fi

n=$(($(ls "$LOG_DIR" | grep -c '\.log$') + 1))

stage() {  # stage <name> <done-marker-file or -> <command...>
  local name="$1" marker="$2"; shift 2
  if [[ "$marker" != "-" && -e "$marker" && "$FORCE" != 1 ]]; then
    echo "== [$name] skipped: $marker already exists (FORCE=1 to rerun)"
    printf '%s\t%s\tskipped\t0\t-\n' "$(date -Is)" "$name" >> "$STATUS"
    return 0
  fi
  local log; log="$LOG_DIR/$(printf '%02d' "$n")_${name}.log"; n=$((n + 1))
  echo "== [$name] started $(date '+%H:%M:%S'), log: $log"
  local t0=$SECONDS rc
  { echo "# $(date -Is) stage=$name host=$(hostname) cmd: $*"; "$@"; } 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  local dt=$((SECONDS - t0))
  if (( rc == 0 )); then
    echo "== [$name] OK in ${dt}s"
    printf '%s\t%s\tok\t%s\t%s\n' "$(date -Is)" "$name" "$dt" "$log" >> "$STATUS"
  else
    echo "== [$name] FAILED (exit $rc) after ${dt}s. See $log" >&2
    printf '%s\t%s\tFAILED(%s)\t%s\t%s\n' "$(date -Is)" "$name" "$rc" "$dt" "$log" >> "$STATUS"
    if [[ "$STOP_ON_FAIL" == 1 ]]; then
      "$PY" scripts/hpc/summarize.py >/dev/null 2>&1 || true
      echo "Stopped. Fix the error above, then rerun the same command (finished stages are skipped)." >&2
      exit 1
    fi
  fi
}

# ---------------------------------------------------------------- stage bodies
s_check() {
  "$PY" - <<'PY' || return $?
import platform, sys
assert sys.version_info >= (3, 10), f"python >= 3.10 required, found {platform.python_version()}"
import torch
print("python", platform.python_version(), "| torch", torch.__version__, "| cuda build", torch.version.cuda)
assert torch.cuda.is_available(), "torch cannot see a GPU: is this terminal on a GPU node, and is torch a CUDA build?"
name = torch.cuda.get_device_name(0)
print("gpu:", name, "| bf16 supported:", torch.cuda.is_bf16_supported())
if "A100" not in name:
    print("WARNING: not an A100; the proposal's numbers are defined on an A100. Note the GPU in the report.")
import semdefect, timm
print("semdefect import ok | timm", timm.__version__)
PY
  nvidia-smi
  if [[ ! -f data_real/carinthia/data/carinthia.csv ]]; then
    echo "error: dataset missing. Run 'bash scripts/hpc/run_pipeline.sh setup' first (CPU session is fine)." >&2
    return 2
  fi
  echo "nproc=$NPROC num_workers=$NUM_WORKERS mem_scope=$MEM_SCOPE HF_HOME=$HF_HOME"
  git rev-parse HEAD 2>/dev/null || echo "git commit: unknown (code from a zip bundle)"
}

s_teacher_profile() {
  local dt
  for dt in fp32 bf16; do
    "$PY" -m semdefect.teacher.profile --model dinov2_vitb14 --checkpoint "$TEACHER_CKPT" --batch-size 32 \
      --img-size 224 --dtype "$dt" --steps 50 --warmup 10 --out "results/teacher_profile_dinov2_vitb14_224_${dt}" || return $?
  done
}

bench() {  # bench <run-name> <harness args...>; retries once with torch_allocator if NVML cannot see the process
  local name="$1"; shift
  local common=(--img-size 224 --warmup 20 --iters 100 --seed 0 --tf32 off --device cuda --batch-sizes "$BATCHES")
  "$PY" -m semdefect.bench.harness --run-name "$name" "$@" "${common[@]}" --memory-scope "$MEM_SCOPE" && return 0
  local rc=$?
  if [[ "$MEM_SCOPE" == nvml_process ]]; then
    echo "!! $name failed with nvml_process (exit $rc); retrying with torch_allocator. Use ONE scope for all rows:"
    echo "!! rerun everything with MEM_SCOPE=torch_allocator if this retry succeeds."
    "$PY" -m semdefect.bench.harness --run-name "$name" "$@" "${common[@]}" --memory-scope torch_allocator
    return $?
  fi
  return $rc
}

s_teacher_bench() {
  bench bench_teacher_dinov2_224 --backend eager --model-kind teacher --model-name dinov2_vitb14 \
    --ckpt "$TEACHER_CKPT" --precision fp32
}

s_student_bench() {
  local parity=(--parity-against-eager --parity-split val --parity-n 64)
  bench bench_student_effb0 --backend eager --model-kind student --model-name efficientnet_b0 \
    --ckpt "$STUDENT_CKPT" --precision fp32 || return $?
  bench bench_student_effb0_compile --backend compile --model-kind student --model-name efficientnet_b0 \
    --ckpt "$STUDENT_CKPT" --precision fp32 --compile-mode default "${parity[@]}"
}

s_quant() {
  local q=(-m semdefect.quant.cli)
  "$PY" "${q[@]}" calib-ids || return $?
  "$PY" "${q[@]}" export-fp32 || return $?
  "$PY" "${q[@]}" ptq-export || return $?
  "$PY" "${q[@]}" qat-train --steps "$QAT_STEPS" --device "$QAT_DEVICE" || return $?
  "$PY" "${q[@]}" fp32-control --steps "$QAT_STEPS" --device "$QAT_DEVICE" || return $?
  "$PY" "${q[@]}" qat-export || return $?
  # Accuracy of each exported graph on VAL (ONNX Runtime CPU: an accuracy check, not a speed result)
  local f
  for f in student_fp32:fp32 student_qdq_ptq:ptq_calibrated student_qdq_qat:qat_trained; do
    "$PY" scripts/eval_onnx.py --onnx "$EXPORT_DIR/${f%%:*}.onnx" --label "${f##*:}" || return $?
  done
}

run_stage() {
  case "$1" in
    check)          stage check - s_check ;;
    data)           stage data data_real/carinthia/data/carinthia.csv bash scripts/greene/fetch_data.sh ;;
    weights)        stage weights - bash scripts/greene/cache_dinov2.sh ;;
    preflight)      stage preflight - env INTERACTIVE=1 bash scripts/greene/preflight.sh ;;
    # CPU test suite as an environment check; a failure is logged but does not stop the GPU stages.
    tests)          STOP_ON_FAIL=0 stage tests - "$PY" -m pytest -q -p no:cacheprovider ;;
    teacher_smoke)  stage teacher_smoke results/teacher_gpu_smoke/metrics.json env HF_HUB_OFFLINE=1 \
                      "$PY" -m semdefect.teacher.train --config "$TEACHER_CFG" --set train.epochs=1 \
                      --set run_name=teacher_gpu_smoke --set data.num_workers="$NUM_WORKERS" ;;
    teacher)        stage teacher results/teacher_dinov2_224/metrics.json env HF_HUB_OFFLINE=1 \
                      "$PY" -m semdefect.teacher.train --config "$TEACHER_CFG" --set data.num_workers="$NUM_WORKERS" ;;
    teacher_profile) stage teacher_profile results/teacher_profile_dinov2_vitb14_224_bf16/metrics.json s_teacher_profile ;;
    teacher_bench)  stage teacher_bench results/bench_teacher_dinov2_224/bench.csv s_teacher_bench ;;
    distill)        stage distill results/distill_effb0/metrics.json env HF_HUB_OFFLINE=1 \
                      "$PY" -m semdefect.distill.train --config configs/distill_effb0.yaml --teacher-ckpt "$TEACHER_CKPT" \
                      --set num_workers="$NUM_WORKERS" ;;
    distill_ce)     stage distill_ce results/distill_effb0_ce_only/metrics.json env HF_HUB_OFFLINE=1 \
                      "$PY" -m semdefect.distill.train --config configs/distill_effb0.yaml --teacher-ckpt "$TEACHER_CKPT" \
                      --set run_name=distill_effb0_ce_only --set alpha=0.0 --set num_workers="$NUM_WORKERS" ;;
    student_bench)  stage student_bench results/bench_student_effb0_compile/bench.csv s_student_bench ;;
    quant)          stage quant "$EXPORT_DIR/eval" s_quant ;;
    summary)        ;;
    *) echo "unknown stage '$1'" >&2; exit 2 ;;
  esac
}

SETUP=(data weights preflight tests)                               # CPU session: needs internet, no GPU
GPU=(check teacher_smoke teacher teacher_profile teacher_bench)     # A100 session: keeps the GPU busy
PART1=("${SETUP[@]}" "${GPU[@]}")
PART2=(check distill distill_ce student_bench quant)
if (( $# == 0 )); then set -- part1; fi
for arg in "$@"; do
  case "$arg" in
    setup) for s in "${SETUP[@]}"; do run_stage "$s"; done ;;
    gpu)   for s in "${GPU[@]}"; do run_stage "$s"; done ;;
    part1) for s in "${PART1[@]}"; do run_stage "$s"; done ;;
    part2) for s in "${PART2[@]}"; do run_stage "$s"; done ;;
    all)   for s in "${PART1[@]}" "${PART2[@]:1}"; do run_stage "$s"; done ;;
    *)     run_stage "$arg" ;;
  esac
done

"$PY" scripts/hpc/summarize.py
echo "== done. Next: bash scripts/hpc/pack_results.sh  (makes a small .tar.gz of results to download; no weights)"
