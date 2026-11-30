#!/usr/bin/env python3
"""Export the same trained QAT weights with both fake-quant transforms disabled."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, Subset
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
assert sha256_file(checkpoint) == expected == "573d27289044b2a1862db04662b9f9793b8ebd1f6cfbeacbf1f57347cad95497"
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
ex = export_onnx(m, 224, path, opset=17, dynamic_batch=True, check_ort=False)
assert ex.checker_ok and ex.n_quantize_linear == ex.n_dequantize_linear == 0
spec = workflow.DataSpec("data_real/carinthia/data/carinthia.csv", "data_real/carinthia",
                         "splits/carinthia_seed42.json", 224)
ds = workflow.eval_loader(spec, split="val", batch_size=2).dataset
assert len(ds)==688
ids = sorted(np.random.default_rng(42).choice(len(ds), size=64, replace=False).tolist())
so = ort.SessionOptions()
so.intra_op_num_threads = min(torch.get_num_threads(), 4)
so.inter_op_num_threads = 1
sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
assert sess.get_providers()==["CPUExecutionProvider"]
def score(batches):
    n, agree, max_abs = 0, 0, 0.
    with torch.inference_mode():
        for x in batches:
            ref = m(x).cpu().numpy()
            out = sess.run(["logits"], {"input":x.numpy()})[0]
            assert ref.shape==out.shape==(len(x),6)
            assert np.isfinite(ref).all() and np.isfinite(out).all()
            n += len(x)
            agree += int((ref.argmax(1)==out.argmax(1)).sum())
            max_abs=max(max_abs,float(np.abs(ref-out).max()))
    return {"n":n,"top1_matches":agree,"max_abs":max_abs,
            "passed":n>0 and n==agree and max_abs<=0.001}
batches=[x for x,_ in DataLoader(Subset(ds,ids),batch_size=2)]
first=torch.cat(batches[:2])
real=score(batches)
dynamic=score([first[:1],first[:3]])
g=torch.Generator().manual_seed(42)
noise=score([torch.randn(2,3,224,224,generator=g)])
rec = {"validation_parity":real, "dynamic_validation_parity":dynamic,
       "noise_diagnostic_only":noise, "validation_indices":ids, "role":"matched FP32 inference baseline, from exactly the QAT-trained weights",
       "not_the_fp32_training_control":True,"source_qat_checkpoint_sha256":expected,
       "best_step":rep["best_step"],"fake_quant_wrappers_bypassed":len(blocks),
       "export_checks":ex.as_dict(),"onnx_sha256":sha256_file(path)}
(a.out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
assert real["n"]==64 and real["passed"] and dynamic["passed"], rec
print("FP32 real-image parity",real,"dynamic",dynamic,"noise diagnostic",noise)
print(path)
