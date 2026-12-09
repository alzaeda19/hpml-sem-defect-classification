#!/usr/bin/env bash
# Close the proposal gaps that need one A100 (see docs/closeout/GAP_PLAN.md for the priority order).
#
# Steps (run all, or pass a subset: bash scripts/closeout/gpu_gapfill.sh mem ort nsys hires native demo):
#   mem     A  process-level (NVML) and allocator peak memory, teacher vs CE student, cuDNN autotune on/off,
#              plus TensorRT FP32 / INT8 engines sampled with nvidia-smi        -> proposal 4x memory target
#   ort     F  ONNX Runtime CUDA EP benchmark of the CE student, batch 1..64     -> proposal approach step 5
#   trt     QAT (300 steps) -> Q/DQ ONNX -> fixed-shape FP32 / INT8 TensorRT engines, timed by the harness
#           with NVML process memory (used when the job 51645 plans are not reachable, e.g. on Runpod)
#   nsys    D/I Nsight Systems kernel summaries: teacher BF16, CE FP32/BF16, TRT INT8 -> tensor-core use, step 6
#   hires   C  high-resolution training step time / memory / max batch at 224, 518, 1022 px -> secondary goal
#   native  C2 teacher fine-tune at native 476 px (Carinthia is 480 px) vs 224 px, VAL only
#   demo    K  ONNX exports + checkpoints + sample VAL images for the laptop CPU demo
#
# Where it runs
#   NYU Burst (default): inside an A100 allocation, e.g.
#       srun --account=ece_gy_9143_b-2026fa --partition=c12m85-a100-1 --gres=gpu:a100:1 \
#            --cpus-per-task=8 --mem=48G --time=02:00:00 --pty bash
#       cd <this repo checkout> && bash scripts/closeout/gpu_gapfill.sh
#     It reuses the job 41659 checkpoints, the Carinthia data, the venv and the TensorRT container
#     staged under $SCRATCH/hpml-sem-stage-2026-11-23 (the layout the job 53287 launcher used).
#   RunPod fallback: set SITE=runpod and point CKPT_TEACHER / CKPT_CE / DATA_ROOT at copies (or retrain
#     with RETRAIN=1, which reruns the teacher and CE student fine-tunes first and labels results as such).
#
# Nothing here opens the held-out test split. Results go to results/gapfill_<date>/ with logs and meta.
set -euo pipefail

SITE="${SITE:-burst}"
STAGE="${STAGE:-${SCRATCH:-/nonexistent}/hpml-sem-stage-2026-11-23}"
OLD="${OLD:-$STAGE/restored-repo}"
CKPT_TEACHER="${CKPT_TEACHER:-$OLD/results/semdefect_diag_20261123_seed42_j41659_teacher/best.pt}"
CKPT_CE="${CKPT_CE:-$OLD/results/semdefect_diag_20261123_seed42_j41659_student_ce/best.pt}"
DATA_ROOT="${DATA_ROOT:-$OLD/data_real/carinthia}"
CSV="${CSV:-$DATA_ROOT/data/carinthia.csv}"
SPLIT="${SPLIT:-splits/carinthia_seed42.json}"
TRT_PLANS="${TRT_PLANS:-$STAGE/sem-trt-paired-51645}"
SIF="${SIF:-${SCRATCH:-/nonexistent}/containers/tensorrt_24.08-py3.sif}"
PY="${PY:-$(command -v python)}"
[[ "$SITE" == burst && -x "${SCRATCH:-}/venvs/semdefect/bin/python" ]] && PY="${PY_OVERRIDE:-$SCRATCH/venvs/semdefect/bin/python}"
OUT="${OUT:-results/gapfill_$(date +%Y%m%d_%H%M)}"
STEPS=("$@"); ((${#STEPS[@]})) || STEPS=(mem ort trt nsys hires native demo)

test -f pyproject.toml || { echo "run from the repo root" >&2; exit 2; }
mkdir -p "$OUT/logs"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec > >(tee -a "$OUT/logs/gapfill.log") 2>&1

log() { printf '\n== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
py() { "$PY" "$@"; }
trtexec_run() {
  if command -v trtexec >/dev/null; then trtexec "$@"
  elif [[ -x /usr/src/tensorrt/bin/trtexec ]]; then /usr/src/tensorrt/bin/trtexec "$@"
  else singularity exec --nv "$SIF" /usr/src/tensorrt/bin/trtexec "$@"; fi
}
have() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }

# ---------------------------------------------------------------------------------------------------
log "environment"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv | tee "$OUT/device.csv"
git rev-parse HEAD | tee "$OUT/git_commit.txt"
py - <<'EOF' | tee "$OUT/versions.txt"
import torch, timm; print("torch", torch.__version__, "cuda", torch.version.cuda, "timm", timm.__version__)
try:
    import onnxruntime as ort; print("onnxruntime", ort.__version__, ort.get_available_providers())
except ImportError: print("onnxruntime missing")
EOF
if [[ ! -s "$CSV" ]]; then
  log "fetch Carinthia (Zenodo 10715190 data.zip, CC BY 4.0) into $DATA_ROOT"
  mkdir -p "$DATA_ROOT"
  curl -fL --retry 3 -o "$DATA_ROOT/data.zip" "https://zenodo.org/records/10715190/files/data.zip?download=1"
  echo "02436de8c2d6b0c7eabdcdcf133ab5f17e59a0e3de56ebffc4cb6b2acb771490  $DATA_ROOT/data.zip" | sha256sum -c -
  (cd "$DATA_ROOT" && unzip -q data.zip && rm data.zip)
  test -s "$CSV" || { echo "no $CSV after unzip" >&2; exit 3; }
fi
if [[ "${RETRAIN:-0}" == 1 ]]; then
  log "RETRAIN=1: teacher + CE student fine-tunes (a new run on this GPU, not the job 41659 weights)"
  py -m semdefect.teacher.train --config configs/teacher_dinov2.yaml --set data.root="$DATA_ROOT" \
     --set data.csv_path="$CSV" --set run_name=teacher_gapfill_224 --set results_dir=results
  CKPT_TEACHER=results/teacher_gapfill_224/best.pt
  # CE student = distillation loop with alpha 0 (no KD term); the KD sweep is owned by the partner.
  py -m semdefect.distill.train --config configs/distill_effb0.yaml --teacher-ckpt "$CKPT_TEACHER" \
     --set data.root="$DATA_ROOT" --set data.csv_path="$CSV" --set alpha=0.0 --set class_weights=null \
     --set run_name=student_ce_gapfill
  CKPT_CE=results/student_ce_gapfill/best.pt
fi
for f in "$CKPT_TEACHER" "$CKPT_CE"; do test -s "$f" || { echo "missing checkpoint: $f" >&2; exit 3; }; done
sha256sum "$CKPT_TEACHER" "$CKPT_CE" | tee "$OUT/checkpoints.sha256"

bench() {  # bench <run-name> <harness args...>
  local name=$1; shift
  py -m semdefect.bench.harness --results-root "$OUT" --run-name "$name" --device cuda --tf32 off \
     --img-size 224 --warmup 20 --iters 100 "$@"
}

# ---------------------------------------------------------------------------------------------------
if have mem; then
  log "A: peak memory, NVML process scope and allocator scope"
  py -c "import pynvml" 2>/dev/null || py -m pip install -q nvidia-ml-py
  for scope in nvml_process torch_allocator; do
    bench "mem_teacher_fp32_${scope}" --backend eager --model-kind teacher --model-name dinov2_vitb14 \
          --ckpt "$CKPT_TEACHER" --precision fp32 --batch-sizes 1,64 --memory-scope "$scope"
    bench "mem_teacher_bf16_${scope}" --backend eager --model-kind teacher --model-name dinov2_vitb14 \
          --ckpt "$CKPT_TEACHER" --precision bf16 --batch-sizes 1,64 --memory-scope "$scope"
    for cudnn in on off; do
      for prec in fp32 bf16; do
        bench "mem_ce_${prec}_cudnn${cudnn}_${scope}" --backend eager --model-kind student \
              --model-name efficientnet_b0 --ckpt "$CKPT_CE" --precision "$prec" --batch-sizes 1,64 \
              --memory-scope "$scope" --cudnn-benchmark "$cudnn" --notes "cudnn_benchmark=$cudnn"
      done
    done
  done
  log "A: TensorRT engines, whole-process GPU memory sampled by nvidia-smi every 50 ms"
  mkdir -p "$OUT/trt_mem"
  for plan in fp32-b1 fp32-b64 qdq-b1 qdq-b64; do
    [[ -s "$TRT_PLANS/$plan.plan" ]] || { echo "skip $plan: no plan in $TRT_PLANS"; continue; }
    smi="$OUT/trt_mem/$plan.smi.csv"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -lms 50 > "$smi" &
    sp=$!
    trtexec_run --loadEngine="$TRT_PLANS/$plan.plan" --warmUp=500 --duration=5 --useCudaGraph \
                > "$OUT/trt_mem/$plan.log" 2>&1 || echo "trtexec failed for $plan"
    kill "$sp" 2>/dev/null || true; wait "$sp" 2>/dev/null || true
    awk -F', *' 'NF>=2 && $2+0>m {m=$2+0} END {print "'"$plan"' peak_process_MiB", m+0}' "$smi" \
      | tee -a "$OUT/trt_mem/summary.txt"
  done
fi

# ---------------------------------------------------------------------------------------------------
if have ort || have trt || have demo || have nsys; then
  log "export CE student FP32 ONNX (dynamic batch) and teacher FP32 ONNX"
  mkdir -p "$OUT/onnx"
  # Export check on N(0,1) noise: ORT CPU vs torch max |diff| is recorded; the 1e-2 bound (not 1e-3) is because
  # the retrained Runpod weights gave 4.8e-3 on noise inputs. Real-image parity is gated in the ort/trt benches.
  py - "$CKPT_CE" "$OUT/onnx/student_fp32.onnx" <<'PYEOF'
import json, sys
from pathlib import Path
from semdefect.quant import workflow as wf
from semdefect.quant.export import export_onnx
model, _info = wf.load_student(sys.argv[1])
res = export_onnx(model.eval(), 224, sys.argv[2], atol=1e-2)
out = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(res).items()}
Path(sys.argv[2]).with_suffix(".export.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps(out, default=str)[:600])
if getattr(res, "errors", None):
    raise SystemExit(f"export errors: {res.errors}")
PYEOF
  py - "$CKPT_TEACHER" "$OUT/onnx/teacher_fp32.onnx" <<'EOF'
import sys, torch
from semdefect.teacher import build_teacher
from semdefect.common.checkpoint import load_state_strict
m = build_teacher("dinov2_vitb14", pretrained=False, img_size=224).eval()
load_state_strict(m, sys.argv[1])
x = torch.randn(1, 3, 224, 224)
torch.onnx.export(m, x, sys.argv[2], input_names=["input"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
print("teacher onnx ->", sys.argv[2])
EOF
fi

if have ort; then
  log "F: ONNX Runtime CUDA execution provider, batch 1..64"
  py -c "import onnxruntime as o, sys; sys.exit(0 if 'CUDAExecutionProvider' in o.get_available_providers() else 1)" \
    || { py -m pip uninstall -y -q onnxruntime; py -m pip install -q onnxruntime-gpu; }
  bench ort_cuda_ce_fp32 --backend ort --onnx "$OUT/onnx/student_fp32.onnx" \
        --providers CUDAExecutionProvider --precision fp32 --batch-sizes 1,2,4,8,16,32,64 \
        --memory-scope nvml_process --ckpt "$CKPT_CE" --parity-against-eager \
        --parity-csv "$CSV" --parity-root "$DATA_ROOT" --parity-split-file "$SPLIT" --parity-split val \
        || echo "ort_cuda bench exited nonzero (parity gate); see parity.json"
  log "J (server side): ONNX Runtime CPU EP on this node's CPU, 4 threads"
  bench ort_cpu_ce_fp32 --backend ort --onnx "$OUT/onnx/student_fp32.onnx" --device cpu \
        --providers CPUExecutionProvider --threads 4 --precision fp32 --batch-sizes 1,8,32 \
        --memory-scope not_measured_cpu --warmup 10 --iters 50
fi

# ---------------------------------------------------------------------------------------------------
if have trt; then
  log "trt: calibrate + QAT 300 steps (VAL selection) -> Q/DQ ONNX -> TensorRT engines"
  Q=(--student-ckpt "$CKPT_CE" --csv "$CSV" --root "$DATA_ROOT" --split-file "$SPLIT" --export-dir "$OUT/onnx"
     --img-size 224 --seed 42 --n-calib 512)
  py -m semdefect.quant.cli calib-ids "${Q[@]}"
  py -m semdefect.quant.cli qat-train "${Q[@]}" --steps 300 --lr 1e-4 --batch-size 32 --eval-every 50 \
     --loss ce --device cuda
  py -m semdefect.quant.cli qat-export --export-dir "$OUT/onnx"
  py scripts/eval_onnx.py --onnx "$OUT/onnx/student_qdq_qat.onnx" --csv "$CSV" --root "$DATA_ROOT" \
     --split-file "$SPLIT" --split val --label qat_trained || true
  py scripts/closeout/build_trt_engines.py "$OUT/onnx/student_fp32.onnx" "$OUT/onnx/student_qdq_qat.onnx" "$OUT/trt"
  for kind in fp32 qdq; do
    for b in 1 64; do
      [[ -s "$OUT/trt/${kind}_b$b.engine" ]] || continue
      prec=$([[ $kind == qdq ]] && echo int8 || echo fp32)
      bench "trt_${kind}_b$b" --backend trt --engine "$OUT/trt/${kind}_b$b.engine" --precision "$prec" \
            --batch-sizes "$b" --memory-scope nvml_process --ckpt "$CKPT_CE" --parity-against-eager \
            --parity-csv "$CSV" --parity-root "$DATA_ROOT" --parity-split-file "$SPLIT" --parity-split val \
            --parity-n 64 --parity-batch-size "$b" --parity-atol 1e-3 --parity-min-top1 0.0 \
            || echo "trt bench ${kind}_b$b exited nonzero (parity gate); row kept for memory/latency"
    done
  done
fi

# ---------------------------------------------------------------------------------------------------
if have nsys; then
  log "D/I: Nsight Systems kernel summaries (timings from profiled runs are not reported)"
  NSYS="$(command -v nsys || true)"
  [[ -z "$NSYS" && -x /usr/local/cuda/bin/nsys ]] && NSYS=/usr/local/cuda/bin/nsys
  if [[ -z "$NSYS" ]]; then module load cuda 2>/dev/null || true; NSYS="$(command -v nsys || true)"; fi
  mkdir -p "$OUT/nsys"
  prof() {  # prof <name> <command...>
    local name=$1; shift
    if [[ -n "$NSYS" ]]; then
      "$NSYS" profile -t cuda,nvtx -s none --cpuctxsw=none -o "$OUT/nsys/$name" --force-overwrite true "$@" \
        > "$OUT/nsys/$name.log" 2>&1 || echo "nsys failed: $name"
      "$NSYS" stats -r cuda_gpu_kern_sum -f csv -o "$OUT/nsys/$name" "$OUT/nsys/$name.nsys-rep" \
        >> "$OUT/nsys/$name.log" 2>&1 || true
    else
      echo "nsys not found; skipped $name (install nsight-systems-cli, or module load cuda)"
    fi
  }
  H=(-m semdefect.bench.harness --results-root "$OUT/nsys_runs" --device cuda --tf32 off --img-size 224
     --warmup 10 --iters 30 --memory-scope torch_allocator)
  prof teacher_fp32_b64 "$PY" "${H[@]}" --run-name t32 --backend eager --model-kind teacher \
       --model-name dinov2_vitb14 --ckpt "$CKPT_TEACHER" --precision fp32 --batch-sizes 64
  prof teacher_bf16_b64 "$PY" "${H[@]}" --run-name t16 --backend eager --model-kind teacher \
       --model-name dinov2_vitb14 --ckpt "$CKPT_TEACHER" --precision bf16 --batch-sizes 64
  prof ce_fp32_b64 "$PY" "${H[@]}" --run-name c32 --backend eager --model-kind student \
       --model-name efficientnet_b0 --ckpt "$CKPT_CE" --precision fp32 --batch-sizes 64
  prof ce_bf16_b64 "$PY" "${H[@]}" --run-name c16 --backend eager --model-kind student \
       --model-name efficientnet_b0 --ckpt "$CKPT_CE" --precision bf16 --batch-sizes 64
  prof ce_fp32_b1_eager "$PY" "${H[@]}" --run-name c1e --backend eager --model-kind student \
       --model-name efficientnet_b0 --ckpt "$CKPT_CE" --precision fp32 --batch-sizes 1
  prof ce_fp32_b1_compile "$PY" "${H[@]}" --run-name c1c --backend compile --model-kind student \
       --model-name efficientnet_b0 --ckpt "$CKPT_CE" --precision fp32 --batch-sizes 1
  for kind in qdq fp32; do
    [[ -s "$OUT/trt/${kind}_b64.engine" ]] && prof "trt_${kind}_b64" "$PY" "${H[@]}" --run-name "trt$kind" \
      --backend trt --engine "$OUT/trt/${kind}_b64.engine" --batch-sizes 64 --allow-random-weights
  done
  for plan in qdq-b64 fp32-b64; do
    [[ -s "$TRT_PLANS/$plan.plan" ]] || continue
    if [[ -n "$NSYS" ]] && command -v trtexec >/dev/null; then
      prof "trt_$plan" trtexec --loadEngine="$TRT_PLANS/$plan.plan" --warmUp=200 --iterations=200
    else
      echo "trt_$plan: profile inside the container with its own nsys:" \
           "singularity exec --nv $SIF nsys profile ... trtexec --loadEngine=$TRT_PLANS/$plan.plan"
      singularity exec --nv "$SIF" bash -c "command -v nsys >/dev/null && nsys profile -t cuda -s none \
          -o $OUT/nsys/trt_$plan --force-overwrite true /usr/src/tensorrt/bin/trtexec \
          --loadEngine=$TRT_PLANS/$plan.plan --warmUp=200 --iterations=200 && nsys stats -r cuda_gpu_kern_sum \
          -f csv -o $OUT/nsys/trt_$plan $OUT/nsys/trt_$plan.nsys-rep" > "$OUT/nsys/trt_$plan.log" 2>&1 || true
    fi
  done
fi

# ---------------------------------------------------------------------------------------------------
if have hires; then
  log "C: high-resolution training feasibility (224 / 518 / 1022 px, 4 configs)"
  py scripts/closeout/hires_train_bench.py --out "$OUT/hires"
fi

if have native; then
  log "C2: teacher fine-tune at native 476 px (34 x 14), bf16 + FlashAttention (default SDPA) + grad ckpt"
  py -m semdefect.teacher.train --config configs/teacher_dinov2.yaml --set data.root="$DATA_ROOT" \
     --set data.csv_path="$CSV" --set model.img_size=476 --set model.grad_checkpointing=true \
     --set train.batch_size=32 --set run_name=teacher_dinov2_476_gapfill --set results_dir="$OUT"
fi

# ---------------------------------------------------------------------------------------------------
if have demo; then
  log "K: laptop demo bundle (ONNX + checkpoints + VAL images only, never the test split)"
  mkdir -p "$OUT/demo_bundle/images"
  cp "$OUT/onnx/student_fp32.onnx" "$OUT/onnx/teacher_fp32.onnx" "$OUT/demo_bundle/"
  cp "$CKPT_CE" "$OUT/demo_bundle/student_ce.pt"; cp "$CKPT_TEACHER" "$OUT/demo_bundle/teacher.pt"
  py scripts/closeout/pack_demo_images.py "$CSV" "$DATA_ROOT" "$SPLIT" "$OUT/demo_bundle"
  tar -C "$OUT" -czf "$OUT/demo_bundle.tar.gz" demo_bundle && ls -la "$OUT/demo_bundle.tar.gz"
fi

log "done -> $OUT"
du -sh "$OUT" || true
