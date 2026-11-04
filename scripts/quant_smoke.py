"""CPU quantization smoke: FP32 student vs CPU INT8 PTQ vs fake-quant QAT, plus Q/DQ ONNX export.

Everything here runs on CPU. CPU INT8 numbers are ACCURACY evidence only; they say nothing
about GPU INT8 speed (that needs TensorRT on an A100, see docs/EXPORT_FEASIBILITY.md).

    PYTHONPATH=src python3 scripts/quant_smoke.py \
        --student-ckpt results/distill_synth_effb0_64/best.pt \
        --csv data/carinthia.csv --root . --split-file data/splits_seed42.json \
        --out results/quant_synth_effb0_64

Writes <out>/quant_smoke.json with the three evaluation reports, the export result and timings.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from semdefect import CLASS_NAMES, NUM_CLASSES
from semdefect.common.metrics import classification_report, macro_f1_drop
from semdefect.common.seed import seed_everything
from semdefect.data import CarinthiaDataset, build_transforms
from semdefect.distill import build_student
from semdefect.quant import (calibrate_fake_quant, count_qdq_nodes, export_onnx, insert_fake_quant, ptq_cpu)


def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x).argmax(1))
            ys.append(y)
    r = classification_report(torch.cat(ys).numpy(), torch.cat(ps).numpy(), NUM_CLASSES, CLASS_NAMES)
    return r.as_dict()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student-ckpt", required=True)
    p.add_argument("--csv", default="data/carinthia.csv")
    p.add_argument("--root", default=".")
    p.add_argument("--split-file", default="data/splits_seed42.json")
    p.add_argument("--out", required=True)
    p.add_argument("--qat-epochs", type=int, default=1)
    p.add_argument("--qat-lr", type=float, default=1e-4)
    p.add_argument("--calib-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    seed_everything(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.student_ckpt, map_location="cpu", weights_only=False)
    name, img = ck["student_name"], int(ck["img_size"])
    sd = ck["student_state_dict"]
    fp32 = build_student(name, num_classes=NUM_CLASSES, pretrained=False, img_size=img)
    fp32.load_state_dict(sd)
    fp32.eval()

    tf_eval, tf_train = build_transforms(img, train=False), build_transforms(img, train=True)
    mk = lambda split, tf: CarinthiaDataset(a.csv, a.root, split_file=a.split_file, split=split, transform=tf)  # noqa: E731
    train_loader = DataLoader(mk("train", tf_train), batch_size=16, shuffle=True)
    calib_loader = DataLoader(mk("train", tf_eval), batch_size=16, shuffle=False)
    test_loader = DataLoader(mk("test", tf_eval), batch_size=32, shuffle=False)
    example = next(iter(calib_loader))[0][:2]
    res = {"student": name, "img_size": img, "device": "cpu", "data": "SYNTHETIC (semdefect.common.synthetic)",
           "note": "CPU INT8 accuracy only; not evidence of GPU INT8 speed"}

    t = time.perf_counter()
    res["fp32"] = evaluate(fp32, test_loader)
    res["fp32_eval_s"] = round(time.perf_counter() - t, 2)

    # PTQ (FX graph mode, fbgemm, minmax observer for speed)
    t = time.perf_counter()
    int8_ptq, ptq_stats = ptq_cpu(copy.deepcopy(fp32), calib_loader, backend="fbgemm",
                                  max_batches=a.calib_batches, example_input=example, observer="minmax")
    res["ptq_stats"] = {k: v for k, v in ptq_stats.items() if isinstance(v, (int, float, str, bool))}
    res["ptq_int8_cpu"] = evaluate(int8_ptq, test_loader)
    res["ptq_time_s"] = round(time.perf_counter() - t, 2)

    # QAT via backend-independent fake quant (the TensorRT export-grade path)
    t = time.perf_counter()
    qat = insert_fake_quant(copy.deepcopy(fp32))
    res["calib_stats"] = calibrate_fake_quant(qat, calib_loader, max_batches=a.calib_batches)
    opt = torch.optim.AdamW(qat.parameters(), lr=a.qat_lr)
    qat.train()
    steps = 0
    for _ in range(a.qat_epochs):
        for x, y in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(qat(x), y)
            loss.backward()
            opt.step()
            steps += 1
    res["qat_steps"] = steps
    res["qat_fakequant_cpu"] = evaluate(qat, test_loader)
    res["qat_time_s"] = round(time.perf_counter() - t, 2)

    for k in ("ptq_int8_cpu", "qat_fakequant_cpu"):
        res[k]["macro_f1_drop_points_vs_fp32"] = macro_f1_drop(res["fp32"]["macro_f1"], res[k]["macro_f1"])

    # Export: FP32 ONNX and Q/DQ ONNX
    t = time.perf_counter()
    e32 = export_onnx(fp32, img, out / f"{name}_fp32.onnx")
    eq = export_onnx(qat.eval(), img, out / f"{name}_qdq.onnx")
    res["export_fp32"] = {k: v for k, v in vars(e32).items() if isinstance(v, (int, float, str, bool))}
    res["export_qdq"] = {k: v for k, v in vars(eq).items() if isinstance(v, (int, float, str, bool))}
    res["qdq_nodes"] = dict(zip(("QuantizeLinear", "DequantizeLinear"), count_qdq_nodes(out / f"{name}_qdq.onnx")))
    res["export_time_s"] = round(time.perf_counter() - t, 2)

    (out / "quant_smoke.json").write_text(json.dumps(res, indent=2))
    summary = {k: (res[k]["macro_f1"], res[k]["accuracy"]) for k in ("fp32", "ptq_int8_cpu", "qat_fakequant_cpu")}
    print("SYNTHETIC / CPU quant smoke (macro_f1, accuracy):", json.dumps(summary, indent=1))
    print("Q/DQ nodes:", res["qdq_nodes"], "| exporters:", e32.exporter, eq.exporter)
    print("wrote", out / "quant_smoke.json")


if __name__ == "__main__":
    main()
