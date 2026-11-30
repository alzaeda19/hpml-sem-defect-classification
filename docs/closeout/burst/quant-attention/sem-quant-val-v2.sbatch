#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-quant-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=sem-quant-val-%j.log
# One validated checkpoint, fixed TRAIN calibration, VAL only. Does not request/execute TEST.
set -euo pipefail
umask 077
base="${SCRATCH:?Run on Burst}/hpml-sem-stage-2026-11-23"
py="$SCRATCH/venvs/semdefect/bin/python"
phase="${1:?Usage: sem-quant-val-v2.sbatch ptq [symmetric|native] OR qat <PTQ job ID>}"
job="${SLURM_JOB_ID:?Run under Slurm}"
repo="$base/restored-repo"
cd "$repo"
test "$(git rev-parse HEAD)" = 7b8a6aa406ed56c7f135c949b35459073794f64e
git diff --quiet HEAD --
export PYTHONPATH="$repo/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$SCRATCH/hf_cache" TORCH_HOME="$SCRATCH/torch_cache" HF_HUB_OFFLINE=1
ckpt=results/semdefect_diag_20261123_seed42_j41659_student_ce/best.pt
csv=data_real/carinthia/data/carinthia.csv
root=data_real/carinthia
split=splits/carinthia_seed42.json
cksha=7238c91fd226834afe1cd1606fb9bdf6a5e63728ab35eb637167cedc5799129a
printf '%s  %s\n' "$cksha" "$ckpt" | sha256sum -c -
test -s "$csv"; test -d "$root"; test -s "$split"
git cat-file blob "HEAD:$split" | cmp - "$split"
"$py" - <<'PY'
import onnx, onnxruntime as ort, timm, torch
assert torch.cuda.device_count() == 1
gpu = torch.cuda.get_device_name(0)
assert gpu == "NVIDIA A100-SXM4-40GB", gpu
assert "CPUExecutionProvider" in ort.get_available_providers()
print({"gpu":gpu, "torch":torch.__version__, "cuda":torch.version.cuda,
       "timm":timm.__version__, "onnx":onnx.__version__, "ort":ort.__version__,
       "ort_available":ort.get_available_providers()})
PY
out="$base/sem-quant-${phase}-$job"
case "$phase" in
  ptq)
    scheme="${2:-symmetric}"
    ;;
  qat)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo 'Supply successful PTQ job number'; exit 2; }
    prev="$base/sem-quant-ptq-$2"
    test -s "$prev/receipt.txt"
    grep -qx "finish_job=$2" "$prev/receipt.txt"
    grep -qx "checkpoint_sha256=$cksha" "$prev/receipt.txt"
    test -s "$prev/ptq_qdq_check.json"
    scheme="$(sed -n 's/^scheme=//p' "$prev/receipt.txt")"
    ;;
  *) echo "Unknown phase: $phase"; exit 2;;
esac
case "$scheme" in symmetric|native) ;; *) echo "Invalid scheme: $scheme"; exit 2;; esac
export SEM_QUANT_SCHEME="$scheme"
mkdir "$out"
launcher_hash="$(sha256sum "$0" | awk '{print $1}')"
echo "START $phase $scheme $job $(date -u +%FT%TZ) $out"
if [[ "$phase" == qat ]]; then grep -qx "launcher_sha256=$launcher_hash" "$prev/receipt.txt"; fi
# Keep repo unchanged. For symmetric activations replace only the process-local freeze
# method; calibration and training still use the pinned repo. Hash this launcher in handoff.
quant() {
  "$py" -u - "$@" <<'PY'
import sys, os, torch
from semdefect.quant import qat
from semdefect.quant.cli import main
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if os.environ["SEM_QUANT_SCHEME"] == "symmetric":
    def freeze(self):
        with torch.no_grad():
            bound = torch.maximum(self.act_min.abs(), self.act_max.abs())
            if not torch.isfinite(bound):
                raise RuntimeError("Unobserved or non-finite activation; cannot calibrate")
            self.act_scale = (bound / self.qmax).clamp_min(1e-8).reshape(())
            self.act_zero_point = torch.zeros_like(self.act_zero_point)
            self.calibrated = torch.ones_like(self.calibrated)
    qat._FakeQuantBase.freeze = freeze
# Acceptance is defined on real VAL inputs; retain fixed-seed N(0,1) as a separate diagnostic.
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from torch.utils.data import DataLoader, Subset
from semdefect.quant import workflow as wf

original_export = wf.export_onnx

def export_with_val_parity(model, img_size, out_path, **kwargs):
    atol = 0.001
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        res = original_export(model, img_size, out_path, check_ort=False, **kwargs)
    if not res.checker_ok:
        return res

    spec = wf.DataSpec(
        "data_real/carinthia/data/carinthia.csv", "data_real/carinthia",
        "splits/carinthia_seed42.json", img_size,
    )
    ds = wf.eval_loader(spec, split="val", batch_size=2).dataset
    if len(ds) < 64:
        raise RuntimeError("Expected at least 64 validation images")
    ids = sorted(np.random.default_rng(42).choice(len(ds), size=64, replace=False).tolist())
    real = [x for x, _ in DataLoader(Subset(ds, ids), batch_size=2, shuffle=False)]
    assert sum(len(x) for x in real) == 64
    first = torch.cat(real[:2])
    gen = torch.Generator().manual_seed(42)
    noise = [torch.randn(2, 3, img_size, img_size, generator=gen) for _ in range(8)]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = min(torch.get_num_threads(), 4)
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), opts, providers=["CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"]

    @torch.inference_mode()
    def compare(inputs):
        worst, matches, count = 0.0, 0, 0
        for x in inputs:
            ref = model(x).cpu().numpy()
            pred = sess.run(["logits"], {"input": x.numpy()})[0]
            if pred.shape != ref.shape or ref.shape != (len(x), 6):
                return {"passed": False, "error": "unexpected output shape"}
            if not (np.isfinite(ref).all() and np.isfinite(pred).all()):
                return {"passed": False, "error": "non-finite logits"}
            worst = max(worst, float(np.abs(pred-ref).max()))
            matches += int((pred.argmax(1) == ref.argmax(1)).sum())
            count += len(x)
        return {"max_abs_diff": worst, "top1_matches": matches, "n": count,
                "atol": atol, "passed": worst <= atol and matches == count}

    report = {"provider": "CPUExecutionProvider", "graph_optimization": "ORT_ENABLE_ALL",
              "seed": 42, "validation_indices": ids, "real_validation": compare(real),
              "dynamic_real_batches_1_and_3": compare([first[:1], first[:3]]),
              "noise_diagnostic_only": compare(noise)}
    path = Path(out_path).with_suffix(".parity.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PARITY {path}: real={report['real_validation']} "
          f"dynamic={report['dynamic_real_batches_1_and_3']} noise={report['noise_diagnostic_only']}")
    required = [report["real_validation"], report["dynamic_real_batches_1_and_3"]]
    res.ort_ok = all(row["passed"] for row in required)
    if all("max_abs_diff" in row for row in required):
        res.ort_max_abs_diff = max(row["max_abs_diff"] for row in required)
    res.ort_providers = sess.get_providers()
    if not res.ort_ok:
        res.errors.append(f"real validation parity failed: see {path}")
    return res

wf.export_onnx = export_with_val_parity

raise SystemExit(main(sys.argv[1:]))
PY
}
# Symmetric Q/DQ gate. ONNX checker + ORT CPU parity are already in the pinned exporter.
qdq_check() {
  "$py" -u - "$@" <<'PY'
import json, os, sys
import numpy as np
import onnx
from onnx import numpy_helper
path, output = sys.argv[1:]
model = onnx.load(path)
onnx.checker.check_model(model, full_check=True)
graph = model.graph
values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
for n in graph.node:
    if n.op_type == "Constant":
        for a in n.attribute:
            if a.name == "value":
                values[n.output[0]] = numpy_helper.to_array(a.t)
for n in graph.node:  # graph order is topological
    if n.op_type == "Identity" and n.input[0] in values:
        values[n.output[0]] = values[n.input[0]]
    if n.op_type == "Cast" and n.input[0] in values:
        to = next(a.i for a in n.attribute if a.name == "to")
        values[n.output[0]] = values[n.input[0]].astype(onnx.helper.tensor_dtype_to_np_dtype(to))
counts = {k: 0 for k in ("QuantizeLinear","DequantizeLinear")}
nonzero = []
unresolved = []
wrong_dtype = []
for n in graph.node:
    if n.op_type not in counts:
        continue
    counts[n.op_type] += 1
    zp = n.input[2] if len(n.input) > 2 else ""
    v = values.get(zp)
    if v is None:
        unresolved.append(n.name or n.output[0])
    else:
        if np.any(v != 0):
            nonzero.append(n.name or n.output[0])
        if v.dtype != np.dtype("int8"):
            wrong_dtype.append(n.name or n.output[0])
ready = all(counts.values()) and not (nonzero or unresolved or wrong_dtype)
record = {"nodes":counts,"nonzero_zero_point":nonzero, "unresolved_zero_point":unresolved,
          "non_int8_zero_point":wrong_dtype, "passes_signed_zero_point_check":ready,
          "note":"Q/DQ graph only; no inference provider, kernel precision, or performance has been verified"}
with open(output,"w") as f:
    json.dump(record,f,indent=2)
print({k:len(v) if isinstance(v,list) else v for k,v in record.items()})
if os.environ["SEM_QUANT_SCHEME"] == "symmetric" and not ready:
    raise SystemExit("Expected constant zero INT8 zero-points in the symmetric ONNX; inspect the report.")
PY
}
eval_onnx() {
  local graph="$1" label="$2"
  "$py" -u scripts/eval_onnx.py --onnx "$out/$graph" --csv "$csv" --root "$root" --split-file "$split" \
    --split val --img-size 224 --batch-size 32 --threads "$OMP_NUM_THREADS" \
    --device cpu --providers CPUExecutionProvider --label "$label" --out "$out/eval_$label"
  test -s "$out/eval_$label/metrics.json"
}
common=(--student-ckpt "$ckpt" --export-dir "$out" --img-size 224 --seed 42 --opset 17)
data=(--csv "$csv" --root "$root" --split-file "$split" --n-calib 512 --calib-batch-size 32 --num-workers 2 --device cuda)
# Override CPU threads used inside the exporter to prevent excessive thread creation.
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
if [[ "$phase" == ptq ]]; then
  quant calib-ids "${common[@]}" "${data[@]}"
  quant export-fp32 "${common[@]}"
  quant ptq-export "${common[@]}" "${data[@]}"
  qdq_check "$out/student_qdq_ptq.onnx" "$out/ptq_qdq_check.json"
  eval_onnx student_fp32.onnx fp32
  eval_onnx student_qdq_ptq.onnx ptq_calibrated
  digest="$(sha256sum "$out/calibration_ids.json" | awk '{print $1}')"
else
  cp "$prev/calibration_ids.json" "$out/calibration_ids.json"
  digest="$(sha256sum "$out/calibration_ids.json" | awk '{print $1}')"
  grep -qx "calibration_ids_sha256=$digest" "$prev/receipt.txt"
  # Same loss, LR, steps, batches, seed, VAL selection rule for the QAT and FP32 control.
  tune=(--steps 300 --lr 0.0001 --batch-size 32 --eval-every 50 --loss ce)
  quant qat-train "${common[@]}" "${data[@]}" "${tune[@]}"
  quant fp32-control "${common[@]}" "${data[@]}" "${tune[@]}"
  quant qat-export --export-dir "$out" --seed 42 --opset 17
  qdq_check "$out/student_qdq_qat.onnx" "$out/qat_qdq_check.json"
  eval_onnx student_qdq_qat.onnx qat_trained
  # Preserve matched Torch training metrics and add the same CPU EP used by other rows.
  test -s "$out/fp32_control/metrics.json"
  quant export-fp32 --student-ckpt "$out/fp32_control/best.pt" \
    --export-dir "$out/fp32_control" --img-size 224 --seed 42 --opset 17
  eval_onnx fp32_control/student_fp32.onnx fp32_control
fi
printf 'finish_job=%s\nphase=%s\nscheme=%s\ncheckpoint_sha256=%s\ncalibration_ids_sha256=%s\nlauncher_sha256=%s\n' \
  "$job" "$phase" "$scheme" "$cksha" "$digest" "$launcher_hash" > "$out/receipt.txt"
echo "FINISH $phase $scheme $job $(date -u +%FT%TZ) $out"
