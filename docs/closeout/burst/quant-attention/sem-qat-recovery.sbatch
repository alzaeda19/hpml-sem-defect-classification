#!/usr/bin/env bash
#SBATCH --job-name=hpml-sem-qat-recovery
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=sem-qat-recovery-%j.log
# VAL only, independent from the rejected 43252 export. No source checkout edits.
set -euo pipefail
umask 077
base="${SCRATCH:?Run on Burst}/hpml-sem-stage-2026-11-23"
repo="$base/restored-repo"
py="$SCRATCH/venvs/semdefect/bin/python"
job="${SLURM_JOB_ID:?Run under Slurm}"
out="$base/sem-qat-recovery-$job"
cal="$base/sem-quant-ptq-43252/calibration_ids.json"
ckpt=results/semdefect_diag_20261123_seed42_j41659_student_ce/best.pt
csv=data_real/carinthia/data/carinthia.csv
root=data_real/carinthia
split=splits/carinthia_seed42.json
commit=7b8a6aa406ed56c7f135c949b35459073794f64e
cksha=7238c91fd226834afe1cd1606fb9bdf6a5e63728ab35eb637167cedc5799129a
cd "$repo"
test "$(git rev-parse HEAD)" = "$commit"
git diff --quiet HEAD --
test -s "$csv" && test -d "$root" && test -s "$cal"
git cat-file blob "HEAD:$split" | cmp - "$split"
printf '%s  %s\n' "$cksha" "$ckpt" | sha256sum -c -
export PYTHONPATH="$repo/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$SCRATCH/hf_cache" TORCH_HOME="$SCRATCH/torch_cache" HF_HUB_OFFLINE=1
mkdir "$out"
cp "$cal" "$out/calibration_ids.json"
cmp "$cal" "$out/calibration_ids.json"
launcher_hash="$(sha256sum "$0" | awk '{print $1}')"
echo "START $job $(date -u +%FT%TZ) $out"
"$py" -u - "$out" "$csv" "$root" "$split" "$ckpt" "$cal" "$launcher_hash" <<'PY'
from pathlib import Path
import json, sys
import numpy as np
import timm
import torch
from semdefect.common.checkpoint import sha256_file
from semdefect.common.seed import seed_everything
from semdefect.data import CarinthiaDataset
from semdefect.quant import qat, workflow as wf
from semdefect.quant.calibration import load_calibration_ids, select_calibration_ids

out, csv, root, split, ckpt, inherited, launcher_hash = sys.argv[1:]
out = Path(out)
assert torch.cuda.device_count() == 1
gpu = torch.cuda.get_device_name(0)
assert gpu == "NVIDIA A100-SXM4-40GB", gpu
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def dump(path, obj):
    t = path.with_suffix(path.suffix+".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    t.replace(path)

cal = out / "calibration_ids.json"
cal_sha = sha256_file(cal)
assert cal_sha == sha256_file(inherited)
rec = load_calibration_ids(cal, split)
assert rec["split"] == "train" and rec["seed"] == 42 and rec["n_requested"] == rec["n_selected"] == 512
ds = CarinthiaDataset(csv, root, split_file=split, split="train")
expected, counts = select_calibration_ids(ds.file_names, ds.labels, 512, 42)
assert len(expected) == len(set(expected)) == 512 and rec["file_names"] == expected
assert rec["per_class_selected"] == {str(k):v for k,v in counts.items()}
spec = wf.DataSpec(csv, root, split, 224, 2)
assert len(wf.eval_loader(spec, split="val").dataset) == 688
cfg = wf.FinetuneConfig(steps=300, lr=1e-4, weight_decay=0.0, batch_size=32,
                       eval_every=50, loss="ce", seed=42, device="cuda")

# Same W8A8 symmetric calibration as 43252. Freeze activation ranges for the whole run;
# weights remain trainable float parameters seen through a signed per-channel STE on every forward.
def freeze(self):
    with torch.no_grad():
        bound = torch.maximum(self.act_min.abs(), self.act_max.abs())
        if not torch.isfinite(bound):
            raise RuntimeError("non-finite or unobserved activation range")
        self.act_scale = (bound / self.qmax).clamp_min(1e-8).reshape(())
        self.act_zero_point = torch.zeros_like(self.act_zero_point)
        self.calibrated = torch.ones_like(self.calibrated)

qat._FakeQuantBase.freeze = freeze
common = {"gpu":gpu,"torch":torch.__version__,"cuda":torch.version.cuda,"timm":timm.__version__,
          "numpy":np.__version__, "source_ckpt_sha256":sha256_file(ckpt), "split_sha256":sha256_file(split),
          "csv_sha256":sha256_file(csv), "launcher_sha256":launcher_hash, "calibration_ids_sha256":cal_sha,
          "calibration_source_job":43252,"n_calib":512,"selection_split":"val","validation_n":688,
          "training":wf.asdict_cfg(cfg), "qat_scheme":"symmetric W8A8; frozen calibrated activations, per-channel weights",
          "deployment_claim": "None. PyTorch fake quantization is not execution by INT8 kernels."}
dump(out/"protocol.json", common)
# The reference is the unmodified source, scored in exactly the training/evaluation runtime.
seed_everything(42)
base_model, _ = wf.load_student(ckpt, img_size=224)
dl = wf.eval_loader(spec, "val")
base_rep = wf.evaluate_torch(base_model, dl, "cuda")
assert base_rep["n_images"] == 688
dump(out/"source_fp32_val.json", base_rep)
del base_model

results = {}
for kind in ("qat", "fp32_control"):
    print("BEGIN training", kind, flush=True)
    seed_everything(42)
    res = wf.run_finetune(kind, ckpt, spec, out, cfg, 512, 32)
    assert res["steps"] == 300 and res["best_step"] in range(50,301,50)
    assert res["calibration_ids_sha256"] == cal_sha
    assert res["best_val"]["n_images"] == 688
    assert [x["step"] for x in res["history"]] == list(range(0,301,50))
    assert all(np.isfinite(x["val"]["macro_f1_4"]) for x in res["history"])
    if kind == "qat":
        assert res["ptq_start"]["n_calib_images"] == 512
        assert res["ptq_start"]["n_fake_quant_modules"] > 0
    # Independent reload ensures checkpoint roundtrip and exact lineage.
    saved_path = res["checkpoint"]["path"]
    if kind == "qat":
        loaded, _ = wf.load_qat_student(saved_path)
        trained_w, _ = wf.load_student(ckpt, img_size=224)
        wrapped = qat.insert_fake_quant(trained_w)
        initial_params, final_params = dict(wrapped.named_parameters()), dict(loaded.named_parameters())
        conv = [k for k in final_params if ".conv.weight" in k or ".linear.weight" in k]
        assert conv and set(initial_params) == set(final_params)
        changed = sum(not torch.equal(initial_params[k], final_params[k]) for k in conv)
        assert changed > 0, "No quantized layer weights updated"
        for module in qat.fake_quant_modules(loaded):
            assert bool(module.calibrated) and module.act_zero_point.item() == 0
            assert torch.isfinite(module.act_scale) and module.act_scale.item() > 0
        del trained_w, wrapped, initial_params, final_params
    else:
        loaded, _ = wf.load_student(saved_path, img_size=224)
        changed = None
    reload_rep = wf.evaluate_torch(loaded, dl, "cuda")
    assert reload_rep["confusion"] == res["best_val"]["confusion"], (kind, "checkpoint reload changed validation outputs")
    del loaded
    results[kind] = {"checkpoint":res["checkpoint"], "steps":res["steps"], "best_step":res["best_step"],
        "step0_val":res["history"][0]["val"], "best_val":reload_rep,
        "changed_quantized_weight_layers":changed}
    dump(out / "trained_progress.json", results)
    print("SAVED", kind, "step", res["best_step"], "4-class VAL F1", reload_rep["macro_f1_4"], flush=True)

ptq = results["qat"]["step0_val"]["macro_f1_4"]
score = results["qat"]["best_val"]["macro_f1_4"]
fp = base_rep["macro_f1_4"]
dump(out/"training_complete.json", {"status":"completed", "protocol":common,"source_fp32":base_rep,
      "same_scheme_ptq_step_zero":results["qat"]["step0_val"],
      "arms":results,"qat_minus_ptq_points":100*(score-ptq),
      "qat_minus_source_fp32_points":100*(score-fp),
      "within_one_point_of_source_fp32_on_val":score >= fp-0.01})
print("FINISH_TRAIN", out/"training_complete.json", flush=True)
PY

# Runtime/export failure is separate from successful training. Preserve both trained
# checkpoints and training receipt before moving to ONNX.
test -s "$out/training_complete.json"
export_status=0
"$py" -u - "$out" "$csv" "$root" "$split" <<'PY' || export_status=$?
from pathlib import Path
import json, sys, traceback

out, csv, root, split = sys.argv[1:]
out = Path(out)
status = {"status":"blocked", "domain":"export_only", "device":"CPUExecutionProvider"}
def write():
    (out/"export_status.json").write_text(json.dumps(status, indent=2)+"\n")

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnx import numpy_helper
    from semdefect.quant import workflow as wf
    from semdefect.quant.export import export_onnx

    model, _ = wf.load_qat_student(out/"qat_trained"/"best.pt")
    model.cpu().eval()
    path = out/"student_qdq_qat.onnx"
    torch.manual_seed(42)
    exported = export_onnx(model, 224, path, opset=17, dynamic_batch=True, check_ort=False)
    status["onnx_export"] = exported.as_dict()
    assert exported.checker_ok and exported.has_qdq
    graph = onnx.load(path).graph
    values = {x.name:numpy_helper.to_array(x) for x in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    values[node.output[0]] = numpy_helper.to_array(attr.t)
        elif node.op_type == "Identity" and node.input[0] in values:
            values[node.output[0]] = values[node.input[0]]
        elif node.op_type == "Cast" and node.input[0] in values:
            t = next(a.i for a in node.attribute if a.name == "to")
            values[node.output[0]] = values[node.input[0]].astype(onnx.helper.tensor_dtype_to_np_dtype(t))
    dq = [n for n in graph.node if n.op_type in ("QuantizeLinear","DequantizeLinear")]
    bad = []
    for node in dq:
        z = values.get(node.input[2]) if len(node.input)>2 else None
        if z is None or z.dtype != np.dtype("int8") or np.any(z!=0):
            bad.append(node.name or node.output[0])
    status["qdq_check"] = {"nodes":len(dq), "non_int8_nonzero_or_unresolved":bad,
                            "passed":bool(dq) and not bad}
    write()
    assert status["qdq_check"]["passed"], "Graph is not yet symmetric signed Q/DQ"
    spec = wf.DataSpec(csv, root, split, 224, 0)
    dl = wf.eval_loader(spec, "val", 8)
    assert len(dl.dataset)==688
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(torch.get_num_threads(), 4)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    assert sess.get_providers() == ["CPUExecutionProvider"]
    worst, agree, count = 0.0, 0, 0
    diagnostic_batches = []
    label_true, ort_preds = [], []
    with torch.inference_mode():
        for x, y in dl:
            if not diagnostic_batches:
                diagnostic_batches = [x[:1],x[:3]]
            ref = model(x).numpy()
            got = sess.run(["logits"],{"input":x.numpy()})[0]
            assert ref.shape == got.shape == (len(x),6)
            assert np.isfinite(ref).all() and np.isfinite(got).all()
            worst=max(worst,float(np.abs(ref-got).max()))
            agree+=int((ref.argmax(1)==got.argmax(1)).sum())
            count+=len(x)
            label_true.extend(y.tolist())
            ort_preds.extend(got.argmax(1).tolist())
        dynamic = []
        for x in diagnostic_batches:
            ref = model(x).numpy()
            got = sess.run(["logits"],{"input":x.numpy()})[0]
            assert ref.shape == got.shape == (len(x),6) and np.isfinite(ref).all() and np.isfinite(got).all()
            dynamic.append({"n":len(x),"max_abs_diff":float(np.abs(ref-got).max()),
                            "agrees":bool(np.array_equal(ref.argmax(1),got.argmax(1)))})
    assert count==688
    from semdefect import CLASS_NAMES
    from semdefect.common.metrics import classification_report
    status["ort_validation"] = classification_report(label_true,ort_preds,6,CLASS_NAMES).as_dict()
    status["parity"] = {"n":count,"top1_matches":agree,"max_abs_logit_diff":worst,"atol":0.001,
                        "dynamic_real_batches_1_and_3":dynamic,
                        "passed":agree==count and worst<=0.001 and all(d["agrees"] and d["max_abs_diff"]<=0.001 for d in dynamic)}
    assert status["parity"]["passed"], "Strict like-for-like CPU ONNX parity gate failed (training remains valid)"
    status["status"]="completed"
    write()
    print("FINISH_EXPORT", out/"export_status.json", flush=True)
except Exception as exc:
    status["error"] = f"{type(exc).__name__}: {exc}"
    write()
    traceback.print_exc()
    raise SystemExit(1)
PY
if (( export_status != 0 )); then
  echo "FINISH_TRAIN_ONLY; export blocked; inspect $out/export_status.json"
  exit 3
fi
echo "FINISH $job $(date -u +%FT%TZ) $out"
