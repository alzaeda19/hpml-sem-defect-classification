"""CPU quantization smoke on the labelled paths: fp32, CPU INT8 (torch.ao PTQ), ptq_calibrated,
qat_trained, fp32_control, plus fp32 / Q/DQ ONNX export and ONNX Runtime CPU scoring.

Everything here runs on CPU and is labelled so. CPU INT8 and ORT CPU EP numbers are ACCURACY
evidence only; they say nothing about GPU INT8 speed (that needs TensorRT on an A100, see
docs/EXPORT_FEASIBILITY.md). All scores are on VAL; the test split is evaluated only with
`--final-test`, reserved for the single final evaluation.

    PYTHONPATH=src python3 scripts/quant_smoke.py --student-ckpt results/distill_synth_effb0_64/best.pt \
        --csv <root>/data/carinthia.csv --root <root> --split-file <splits.json> --out results/quant_synth_effb0_64

Writes into <out>: calibration_ids.json, student_fp32.onnx, student_qdq_ptq.onnx, student_qdq_qat.onnx,
qat_trained/best.pt, fp32_control/best.pt, the per-step JSON and provenance, and quant_smoke.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from semdefect.common.metrics import macro_f1_drop
from semdefect.common.seed import seed_everything
from semdefect.quant import ptq_cpu
from semdefect.quant import workflow as wf
from semdefect.quant.evaluate import evaluate_onnx, evaluate_torch
from semdefect.quant.qat import available_backends


def _short(rep: dict) -> dict:
    return {"macro_f1_4": rep["macro_f1_4"], "macro_f1": rep["macro_f1"], "accuracy": rep["accuracy"],
            "per_class_f1": {k: v["f1"] for k, v in rep["per_class"].items()}, "n_images": rep["n_images"],
            "provider": rep.get("provider")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student-ckpt", required=True)
    p.add_argument("--csv", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--img-size", type=int, default=None, help="default: checkpoint img_size")
    p.add_argument("--n-calib", type=int, default=64)
    p.add_argument("--qat-steps", type=int, default=20, help="same N for qat_trained and fp32_control")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--loss", choices=["ce"], default="ce", help="KD needs a teacher; use the quant CLI for ce+kd")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-torchao", action="store_true", help="skip the torch.ao CPU INT8 PTQ row")
    p.add_argument("--final-test", action="store_true", help="ALSO score the test split (final evaluation only)")
    a = p.parse_args(argv)
    seed_everything(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    fp32, info = wf.load_student(a.student_ckpt, img_size=a.img_size)
    img = info["img_size"]
    spec = wf.DataSpec(a.csv, a.root, a.split_file, img)
    val = wf.eval_loader(spec, "val", 32)
    res: dict = {"student": info["student_name"], "img_size": img, "device": "cpu", "eval_split": "val",
                 "note": "CPU only. INT8 rows are accuracy evidence, not GPU INT8 speed evidence.",
                 "labels": {"fp32": "student as loaded", "cpu_int8_ptq_torchao": "torch.ao FX PTQ, CPU INT8 kernels",
                            wf.LABEL_PTQ: "fake quant calibrated, 0 training steps (PTQ)",
                            wf.LABEL_QAT: f"PTQ model fine-tuned {a.qat_steps} steps, {a.loss}, val-selected",
                            wf.LABEL_FP32_CONTROL: f"fp32 fine-tuned {a.qat_steps} steps, {a.loss}, val-selected"},
                 "torch": {}, "onnx_cpu_ep": {}, "timings_s": {}}
    res["torch"]["fp32"] = _short(evaluate_torch(fp32, val))

    t = time.perf_counter()
    e32 = wf.run_export_fp32(a.student_ckpt, out, img_size=img)
    ptq = wf.run_ptq_export(a.student_ckpt, spec, out, n_calib=a.n_calib, seed=a.seed)
    res["timings_s"]["export_fp32_and_ptq"] = round(time.perf_counter() - t, 2)
    res["calibration_ids"] = ptq["calibration_ids"]
    res["qdq_nodes_ptq"] = [ptq["export"]["n_quantize_linear"], ptq["export"]["n_dequantize_linear"]]

    if not a.skip_torchao and "fbgemm" in available_backends():
        dl, _, _ = wf.calib_loader(spec, out, a.n_calib, a.seed)
        example = next(iter(dl))[0][:2]
        int8, st = ptq_cpu(copy.deepcopy(fp32), dl, backend="fbgemm", example_input=example, observer="minmax")
        res["torch"]["cpu_int8_ptq_torchao"] = _short(evaluate_torch(int8, val))
        res["torchao_ptq_stats"] = {k: v for k, v in st.items() if isinstance(v, (int, float, str, bool))}

    cfg = wf.FinetuneConfig(steps=a.qat_steps, lr=a.lr, batch_size=a.batch_size, eval_every=a.eval_every,
                            loss=a.loss, seed=a.seed, device="cpu")
    t = time.perf_counter()
    qat = wf.run_finetune("qat", a.student_ckpt, spec, out, cfg, n_calib=a.n_calib)
    ctl = wf.run_finetune("fp32_control", a.student_ckpt, spec, out, cfg, n_calib=a.n_calib)
    res["timings_s"]["qat_and_control"] = round(time.perf_counter() - t, 2)
    res["torch"][wf.LABEL_PTQ] = qat["history"][0]["val"]  # step 0 of QAT is exactly the PTQ model
    res["torch"][wf.LABEL_QAT] = {**qat["history"][[h["step"] for h in qat["history"]].index(qat["best_step"])]["val"],
                                  "best_step": qat["best_step"]}
    res["torch"][wf.LABEL_FP32_CONTROL] = {**ctl["history"][[h["step"] for h in ctl["history"]].index(ctl["best_step"])]["val"],
                                           "best_step": ctl["best_step"]}
    qx = wf.run_qat_export(qat["checkpoint"]["path"], out)

    for label, onnx_name in (("fp32", wf.FP32_ONNX), (wf.LABEL_PTQ, wf.PTQ_ONNX), (wf.LABEL_QAT, wf.QAT_ONNX)):
        res["onnx_cpu_ep"][label] = _short(evaluate_onnx(out / onnx_name, val, ["CPUExecutionProvider"]))
    base = res["onnx_cpu_ep"]["fp32"]["macro_f1_4"]
    for label in (wf.LABEL_PTQ, wf.LABEL_QAT):
        res["onnx_cpu_ep"][label]["macro_f1_4_drop_points_vs_fp32"] = macro_f1_drop(base, res["onnx_cpu_ep"][label]["macro_f1_4"])
    res["qat_vs_ptq_macro_f1_4_points"] = 100.0 * (res["onnx_cpu_ep"][wf.LABEL_QAT]["macro_f1_4"]
                                                   - res["onnx_cpu_ep"][wf.LABEL_PTQ]["macro_f1_4"])
    res["exports"] = {"fp32": e32["onnx"], wf.LABEL_PTQ: ptq["onnx"], wf.LABEL_QAT: qx["onnx"]}

    if a.final_test:
        test = wf.eval_loader(spec, "test", 32)
        res["final_test_onnx_cpu_ep"] = {label: _short(evaluate_onnx(out / n, test, ["CPUExecutionProvider"]))
                                         for label, n in (("fp32", wf.FP32_ONNX), (wf.LABEL_PTQ, wf.PTQ_ONNX),
                                                          (wf.LABEL_QAT, wf.QAT_ONNX))}

    (out / "quant_smoke.json").write_text(json.dumps(res, indent=2, default=str))
    summary = {k: round(v["macro_f1_4"], 4) for k, v in res["onnx_cpu_ep"].items()}
    print("CPU quant smoke, VAL macro_f1_4 (ORT CPU EP):", json.dumps(summary))
    print("torch VAL macro_f1_4:", json.dumps({k: round(v["macro_f1_4"], 4) for k, v in res["torch"].items()}))
    print("wrote", out / "quant_smoke.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
