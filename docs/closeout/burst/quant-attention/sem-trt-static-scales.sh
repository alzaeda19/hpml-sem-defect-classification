#!/usr/bin/env bash
(
set -euo pipefail
umask 077
base="${SCRATCH:?Run in the Burst terminal}/hpml-sem-stage-2026-11-23"
cd "$base/restored-repo"
test "$(git rev-parse HEAD)" = 7b8a6aa406ed56c7f135c949b35459073794f64e
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "$base/sem-qdq-static-scales-43321.XXXXXX")
echo "Diagnostic directory: $out"
tar -czf "$out/job-50573-evidence.tar.gz" --exclude='*.plan' -C "$base" \
  sem-trt-paired-50573 fp32-benchmark/sem-trt-paired-50573.log \
  sem-qdq-head-static-43321-9lyoyy7b/receipt.json
sha256sum "$out/job-50573-evidence.tar.gz" | tee "$out/archive.sha256"
"$SCRATCH/venvs/semdefect/bin/python" -u - "$base" "$out" <<'PY' | tee "$out/validation.log"
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from semdefect.quant.workflow import DataSpec, eval_loader

base, out = map(Path, sys.argv[1:])
src = base / "sem-qat-recovery-43321/student_qdq_qat.onnx"
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

expected_hash = "1cf274fbdce7c1f0f5b53c2d32e25de4d9e36669c47b5fc84f691eb81aefd7c8"
if digest(src) != expected_hash:
    raise ValueError("Original job 43321 Q/DQ hash differs")
model = onnx.load(src)
g = model.graph
inits = {t.name: t for t in g.initializer}
graph_inputs = {v.name for v in g.input}
producers = {v: n for n in g.node for v in n.output if v}
scales = {}
for n in g.node:
    if n.op_type != "QuantizeLinear" or n.input[0] not in inits:
        continue
    scale = n.input[1]
    axis = next((a.i for a in n.attribute if a.name == "axis"), None)
    prod = producers.get(scale)
    if axis == 0 and prod is not None and prod.op_type == "Div":
        scales.setdefault(scale, []).append((n.name, n.input[0]))

targets = {name for uses in scales.values() for name, _ in uses}
for reported in ("/conv_head/QuantizeLinear_1",
                 "/blocks/blocks.6/blocks.6.0/conv_pwl/QuantizeLinear_1"):
    if reported not in targets:
        raise ValueError("Reported node does not match the proposed edit: " + reported)

# Evaluate only deterministic, initializer-backed arithmetic. No image input is supplied.
allowed = {"Constant", "Identity", "Abs", "Flatten", "Reshape", "ReduceMax",
           "Clip", "Div", "Cast", "Max", "Shape", "Gather", "Concat", "Unsqueeze",
           "Squeeze", "Slice", "Transpose", "ConstantOfShape"}
needed = set()
def visit(name):
    if not name or name in needed:
        return
    if name in graph_inputs:
        raise ValueError("Scale depends on a model input: " + name)
    needed.add(name)
    if name in inits:
        return
    n = producers[name]
    if n.domain not in ("", "ai.onnx") or n.op_type not in allowed:
        raise ValueError("Unexpected scale producer: " + n.op_type + " " + name)
    for value in n.input:
        visit(value)

for name in scales:
    visit(name)
scale_graph = helper.make_graph(
    [n for n in g.node if any(v in needed for v in n.output)],
    "frozen_weight_scales", [],
    [helper.make_tensor_value_info(s, TensorProto.FLOAT, [None]) for s in scales],
    initializer=[t for t in g.initializer if t.name in needed])
probe = helper.make_model(scale_graph, opset_imports=list(model.opset_import))
probe.ir_version = model.ir_version
onnx.checker.check_model(probe)
opts = ort.SessionOptions()
opts.intra_op_num_threads = opts.inter_op_num_threads = 1
def session(source):
    return ort.InferenceSession(source, opts, providers=["CPUExecutionProvider"])

values = session(probe.SerializeToString()).run(list(scales), {})
edits = {}
for (name, uses), value in zip(scales.items(), values):
    for node_name, weight_name in uses:
        w = numpy_helper.to_array(inits[weight_name])
        ref = np.maximum(np.abs(w).reshape(w.shape[0], -1).max(axis=1), 1e-8) / 127
        if (value.dtype != np.float32 or not np.array_equal(value, ref)
                or not np.isfinite(value).all() or not (value > 0).all()):
            raise ValueError("Exported scale check failed: " + node_name)
    div = producers[name]
    if list(div.output) != [name]:
        raise ValueError("Unexpected Div outputs: " + name)
    g.node.remove(div)
    g.initializer.append(numpy_helper.from_array(value, name=name))
    edits[name] = [node_name for node_name, _ in uses]

dst = out / "student_qdq_static_weight_scales.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, dst)
print(f"Stored {len(edits)} computed scales serving {len(targets)} weight quantizers.")
print("Candidate:", dst)
original, modified = session(str(src)), session(str(dst))
spec = DataSpec("data_real/carinthia/data/carinthia.csv", "data_real/carinthia",
                "splits/carinthia_seed42.json", 224)
loader = eval_loader(spec, split="val", batch_size=4)
n = matches = 0
max_delta = 0.0
for images, _ in loader:
    feed = {"input": images.numpy()}
    a = original.run(["logits"], feed)[0]
    b = modified.run(["logits"], feed)[0]
    if a.shape != (len(images), 6) or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid logits")
    n += len(images)
    matches += int((a.argmax(1) == b.argmax(1)).sum())
    max_delta = max(max_delta, float(np.max(np.abs(a - b))))

receipt = dict(source_sha256=expected_hash, candidate_sha256=digest(dst), split="val",
               stored_scales=len(edits), weight_quantizers=len(targets), images=n,
               top1_matches=matches, max_abs_logit_delta=max_delta, atol=0.001,
               passed=n == matches == 688 and max_delta <= 0.001)
(out / "receipt.json").write_text(json.dumps(dict(receipt, edits=edits), indent=2) + "\n")
print(json.dumps(receipt, indent=2))
if not receipt["passed"]:
    raise SystemExit("Parity failed; retain as diagnostic only.")
PY
)
