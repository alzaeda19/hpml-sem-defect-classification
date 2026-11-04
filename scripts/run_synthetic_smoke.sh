#!/usr/bin/env bash
# Reproduces the SYNTHETIC / CPU smoke pipeline of 2026-11-03 end to end.
# Nothing here touches real data, GPUs, Slurm or the network. Expect about 6 minutes on 2 cores.
#
#   bash scripts/run_synthetic_smoke.sh [results/synthetic_cpu_<date>]
#
# Isolation: all synthetic files live under SYNTH_ROOT (default data_synthetic/, git-ignored), never under
# data/, which is reserved for the real Carinthia download. The script refuses to run if SYNTH_ROOT exists
# without the marker file it writes itself, so it can never overwrite a directory it did not create.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
R="${1:-results/synthetic_cpu_$(date +%F)}"
SYNTH_ROOT="${SYNTH_ROOT:-data_synthetic}"
MARKER="$SYNTH_ROOT/SYNTHETIC_DATA_MARKER"
CSV="$SYNTH_ROOT/data/carinthia.csv"
SPLIT="$SYNTH_ROOT/splits_seed42.json"

# ---- fail-fast guards (never delete anything) ----
case "$SYNTH_ROOT" in data|data/|./data|./data/) echo "refusing: SYNTH_ROOT must not be the real data/ directory" >&2; exit 2;; esac
if [ -e "$SYNTH_ROOT" ] && [ ! -f "$MARKER" ]; then
  echo "refusing: $SYNTH_ROOT exists and has no $MARKER; it may hold real data. Choose another SYNTH_ROOT." >&2
  exit 2
fi
mkdir -p "$SYNTH_ROOT" "$R"
echo "synthetic data written by scripts/run_synthetic_smoke.sh; safe to delete" > "$MARKER"
log() { echo "[$(date +%T)] $*" | tee -a "$R/00_run.log"; }
log "start; git $(git rev-parse --short HEAD 2>/dev/null || echo n/a); torch $(python3 -c 'import torch;print(torch.__version__)'); SYNTH_ROOT=$SYNTH_ROOT"

# 1. synthetic dataset (582 images, 64 px, real class-imbalance pattern incl. class 2 = 8 and class 5 = 4)
SYNTH_ROOT="$SYNTH_ROOT" python3 - <<'EOF' | tee "$R/01_make_synthetic.log"
import os
from pathlib import Path
from semdefect.common.synthetic import make_synthetic_carinthia
counts = {1: 120, 2: 8, 3: 100, 4: 100, 5: 4, 6: 250}
csv = make_synthetic_carinthia(Path(os.environ["SYNTH_ROOT"]), image_size=64, seed=0, counts=counts)
print("SYNTHETIC dataset written:", csv, "images:", sum(counts.values()), "counts:", counts)
EOF

# 2. verification report and seed-42 splits (near-duplicate groups honoured)
python3 scripts/verify_dataset.py --root "$SYNTH_ROOT" --out "$R/verify_report_synthetic.json" | tee "$R/02_verify_dataset.log"
python3 -W ignore -m semdefect.data.splits --csv "$CSV" --out "$SPLIT" --seed 42 \
    --near-dup-report "$R/verify_report_synthetic.json" | tee "$R/03_splits.log"
cp "$SPLIT" "$R/splits_seed42_synthetic.json"

D="--set data.csv_path=$CSV --set data.root=$SYNTH_ROOT --set data.split_file=$SPLIT"

# 3. stand-in teacher (resnet18, random init) 4 epochs
python3 -W ignore -m semdefect.teacher.train --config configs/teacher_smoke.yaml $D \
    --set run_name=teacher_synth_resnet18_64 --set train.epochs=4 --set train.class_balanced=true | tee "$R/04_teacher_train.log"

# 4. distillation into EfficientNet-B0, 4 epochs
python3 -W ignore -m semdefect.distill.train --config configs/distill_smoke.yaml $D \
    --teacher-ckpt results/teacher_synth_resnet18_64/best.pt --split-file "$SPLIT" \
    --set run_name=distill_synth_effb0_64 --set student.name=efficientnet_b0 --set img_size=64 \
    --set epochs=4 --set class_weights=balanced | tee "$R/05_distill_train.log"

# 5. quantization: FP32 vs CPU PTQ vs fake-quant QAT, ONNX fp32 + Q/DQ export
python3 -W ignore scripts/quant_smoke.py --student-ckpt results/distill_synth_effb0_64/best.pt \
    --csv "$CSV" --root "$SYNTH_ROOT" --split-file "$SPLIT" --out results/quant_synth_effb0_64 | tee "$R/06_quant_smoke.log"

# 6. benchmarks (CPU, 1 thread): teacher eager; student eager / compile / ORT fp32 / ORT Q/DQ
B="--batch-sizes 1,8,32 --img-size 64 --warmup 5 --iters 30 --device cpu --threads 1"
P="--parity-csv $CSV --parity-root $SYNTH_ROOT --parity-split-file $SPLIT"   # real-image parity on the SYNTHETIC val split
{
python3 -W ignore -m semdefect.bench.harness --backend eager --model-name resnet18 --model-kind teacher \
    --ckpt results/teacher_synth_resnet18_64/best.pt $B --run-name bench_synth_teacher_resnet18_eager_cpu --notes "SYNTHETIC teacher stand-in, CPU"
python3 -W ignore -m semdefect.bench.harness --backend eager --model-name efficientnet_b0 --model-kind student \
    --ckpt results/distill_synth_effb0_64/best.pt $B --run-name bench_synth_student_effb0_eager_cpu --notes "SYNTHETIC student, CPU"
python3 -W ignore -m semdefect.bench.harness --backend compile --model-name efficientnet_b0 --model-kind student \
    --ckpt results/distill_synth_effb0_64/best.pt $B --parity-against-eager $P --run-name bench_synth_student_effb0_compile_cpu --notes "SYNTHETIC student, CPU, torch.compile"
python3 -W ignore -m semdefect.bench.harness --backend ort --model-name efficientnet_b0 --model-kind student \
    --onnx results/quant_synth_effb0_64/student_fp32.onnx --providers CPUExecutionProvider \
    --ckpt results/distill_synth_effb0_64/best.pt $B --parity-against-eager $P --run-name bench_synth_student_effb0_ort_cpu --notes "SYNTHETIC student, ORT CPU fp32"
python3 -W ignore -m semdefect.bench.harness --backend ort --model-name efficientnet_b0 --model-kind student \
    --onnx results/quant_synth_effb0_64/student_qdq_ptq.onnx --providers CPUExecutionProvider \
    $B --run-name bench_synth_student_effb0_ort_qdq_cpu --notes "SYNTHETIC student, ORT CPU Q/DQ int8 graph (CPU EP, accuracy path only)"
} 2>&1 | tee "$R/07_bench.log"

# 6b. parity on REAL synthetic images (the harness parity input is N(0,1) noise; see docs/BENCH_PROTOCOL.md)
python3 -W ignore scripts/parity_check.py --ckpt results/distill_synth_effb0_64/best.pt \
    --onnx results/quant_synth_effb0_64/student_fp32.onnx --csv "$CSV" --root "$SYNTH_ROOT" --split-file "$SPLIT" \
    --img-size 64 | tee "$R/08_parity_check.log"

# 7. profiler CLI and test suite
python3 -W ignore -m semdefect.teacher.profile --model resnet18 --checkpoint results/teacher_synth_resnet18_64/best.pt \
    --img-size 64 --batch-size 32 --steps 20 --warmup 5 --device cpu --out results/profile_synth_teacher_resnet18_cpu | tee "$R/10_teacher_profile.log"
python3 -m pytest -p no:cacheprovider -W ignore -o addopts="" -q | tail -3 | tee "$R/11_full_suite.txt"

# 8. collect the small artifacts next to the logs (bench.csv, metrics.json; never .pt / .onnx)
for d in teacher_synth_resnet18_64 distill_synth_effb0_64 quant_synth_effb0_64 profile_synth_teacher_resnet18_cpu \
         bench_synth_teacher_resnet18_eager_cpu bench_synth_student_effb0_eager_cpu bench_synth_student_effb0_compile_cpu \
         bench_synth_student_effb0_ort_cpu bench_synth_student_effb0_ort_qdq_cpu; do
  mkdir -p "$R/artifacts/$d"
  find "results/$d" -maxdepth 1 -type f \( -name '*.json' -o -name '*.csv' -o -name '*.yaml' -o -name '*.txt' \) -exec cp {} "$R/artifacts/$d/" \;
done
log "done -> $R"
