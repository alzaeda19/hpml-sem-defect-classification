#!/usr/bin/env python3
"""Export the same trained QAT weights with both fake-quant transforms disabled."""
import argparse
import json
import os
from pathlib import Path

import torch
from semdefect.common.checkpoint import read_checkpoint, sha256_file
from semdefect.quant import qat, workflow
from semdefect.quant.export import export_onnx

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--result-dir", type=Path, required=True, help="completed sem-qat-recovery-<job> path")
p.add_argument("--out", type=Path, required=True, help="fresh directory outside the pinned repo")
a = p.parse_args()
receipt = json.loads((a.result_dir/"training_complete.json").read_text())
assert receipt["status"] == "completed"
rep = receipt["arms"]["qat"]
assert rep["steps"]==300 and rep["best_step"] in range(50,301,50)
checkpoint=(a.result_dir/"qat_trained"/"best.pt").resolve(strict=True)
expected=rep["checkpoint"]["sha256"]
assert sha256_file(checkpoint) == expected
_, meta, key = read_checkpoint(checkpoint)
assert key == "qat_state_dict" and meta["best_step"] == rep["best_step"]
assert meta["student_name"] == "efficientnet_b0" and meta["img_size"] == 224
m, _ = workflow.load_qat_student(checkpoint)
m.cpu().eval()
blocks = qat.fake_quant_modules(m)
assert blocks and all(b.fake_quant_enabled for b in blocks)
for layer in blocks:
    layer.fake_quant_enabled=False
assert not any(b.fake_quant_enabled for b in blocks)
torch.manual_seed(42)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
a.out.mkdir(exist_ok=False)
path = a.out / "student_same_qat_weights_fp32.onnx"
ex = export_onnx(m, 224, path, opset=17, dynamic_batch=True, check_ort=True)
rec = {"role":"matched FP32 inference baseline, from exactly the QAT-trained weights",
       "not_the_fp32_training_control":True,"source_qat_checkpoint_sha256":expected,
       "best_step":rep["best_step"],"fake_quant_wrappers_bypassed":len(blocks),
       "export_checks":ex.as_dict(),"onnx_sha256":sha256_file(path)}
(a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
assert ex.checker_ok and ex.ort_ok and ex.n_quantize_linear == ex.n_dequantize_linear == 0, rec
print(path)
