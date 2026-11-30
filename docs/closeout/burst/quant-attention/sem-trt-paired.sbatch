#!/usr/bin/env bash
#SBATCH --job-name=sem-trt-paired
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=24G
#SBATCH --time=00:35:00
#SBATCH --output=sem-trt-paired-%j.log
set -euo pipefail
umask 077
if [[ $# != 4 ]]; then
  echo 'usage: sem-trt-paired.sbatch <trtexec path or .sif> <fp32.onnx> <qdq.onnx> <diagnostic|val-qualified>'
  exit 2
fi
runtime=$1; fp=$2; qdq=$3; label=$4
case "$label" in diagnostic|val-qualified) ;; *) exit 2;; esac
base="${SCRATCH:?Run on Burst}/hpml-sem-stage-2026-11-23"
py="$SCRATCH/venvs/semdefect/bin/python"
for f in "$runtime" "$fp" "$qdq"; do [[ "$f" = /* && -s "$f" ]] || exit 3; done
[[ "$fp" == "$base/"* && "$qdq" == "$base/"* ]] || exit 3
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA A100-SXM4-40GB"
out="$base/sem-trt-paired-${SLURM_JOB_ID:?}"
mkdir "$out"
if [[ "$runtime" == *.sif ]]; then
  cli=(singularity exec --nv --bind "$base:$base" "$runtime" /workspace/tensorrt/bin/trtexec)
else
  test -x "$runtime"; cli=("$runtime")
fi
sha256sum "$fp" "$qdq" "$runtime" > "$out/input_sha256.txt"
nvidia-smi -q > "$out/device.txt"
printf 'label=%s\nfp=%s\nqdq=%s\n' "$label" "$fp" "$qdq" > "$out/context.txt"
"${cli[@]}" --help > "$out/trtexec-help.log" 2>&1
for flag in stronglyTyped noTF32 noDataTransfers exportTimes exportLayerInfo exportProfile separateProfileRun; do
  grep -q -- "--$flag" "$out/trtexec-help.log" || { echo "Runtime lacks --$flag; inspect help."; exit 4; }
done
"$py" - "$fp" "$qdq" <<'PY'
import sys
import onnx
from onnx import TensorProto
for kind, path in zip(("fp32", "qdq"), sys.argv[1:]):
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model, full_check=True)
    graph = model.graph
    assert len(graph.input) == 1 and graph.input[0].name == "input"
    t = graph.input[0].type.tensor_type
    assert t.elem_type == TensorProto.FLOAT
    assert [d.dim_value for d in t.shape.dim][1:] == [3, 224, 224]
    ops = [n.op_type for n in graph.node]
    assert all((op in ops) == (kind == "qdq") for op in ("QuantizeLinear","DequantizeLinear"))
PY
for batch in 1 64; do
  shape="input:${batch}x3x224x224"
  for mode in fp32 qdq; do
    stem="$out/${mode}-b${batch}"
    model="$fp"; [[ "$mode" != qdq ]] || model="$qdq"
    "${cli[@]}" --onnx="$model" --saveEngine="$stem.plan" --skipInference \
      --minShapes="$shape" --optShapes="$shape" --maxShapes="$shape" \
      --stronglyTyped --noTF32 --profilingVerbosity=detailed \
      > "$stem.build.log" 2>&1 || { tail -n 30 "$stem.build.log"; exit 5; }
    "${cli[@]}" --loadEngine="$stem.plan" --shapes="$shape" --noDataTransfers \
      --warmUp=1000 --duration=5 --iterations=100 --percentile=50,95,99 \
      --exportTimes="$stem.times.json" --exportLayerInfo="$stem.layers.json" \
      --separateProfileRun --exportProfile="$stem.profile.json" \
      > "$stem.bench.log" 2>&1 || { tail -n 30 "$stem.bench.log"; exit 6; }
    test -s "$stem.times.json" && test -s "$stem.layers.json" && test -s "$stem.profile.json"
    sha256sum "$stem.plan" >> "$out/engine_sha256.txt"
    grep -E 'Throughput:|GPU Compute Time:|Latency:' "$stem.bench.log" || true
  done
done
echo "FINISH $label ${SLURM_JOB_ID} $out; inspect timed compute tactics for INT8 before claiming measured INT8 performance"
