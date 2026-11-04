"""Regression tests for the labelled quant workflow (2026-11-03 review): calibration ids, PTQ vs trained QAT vs
fp32 control, strict loading, eval_onnx, canonical .engine names. CPU only, synthetic data, tiny models."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mobilenetv3_small_100"


@pytest.fixture(scope="module")
def setup(synthetic_root, synthetic_csv, tmp_path_factory):
    from semdefect.data import make_splits
    from semdefect.distill import build_student

    d = tmp_path_factory.mktemp("quantwf")
    split = d / "splits.json"
    make_splits(synthetic_csv, seed=42, out_json=split)
    torch.manual_seed(0)
    m = build_student(MODEL, num_classes=6, pretrained=False, img_size=32)
    ck = d / "student.pt"
    torch.save({"student_state_dict": m.state_dict(), "student_name": MODEL, "img_size": 32}, ck)
    return {"dir": d, "split": split, "ckpt": ck, "csv": synthetic_csv, "root": synthetic_root}


def test_calibration_ids_train_only_stratified_deterministic(setup, tmp_path):
    from semdefect.quant.calibration import allocate_per_class, write_calibration_ids

    a = write_calibration_ids(setup["csv"], setup["root"], setup["split"], tmp_path / "a.json", 24, seed=7)
    b = write_calibration_ids(setup["csv"], setup["root"], setup["split"], tmp_path / "b.json", 24, seed=7)
    c = write_calibration_ids(setup["csv"], setup["root"], setup["split"], tmp_path / "c.json", 24, seed=8)
    split = json.loads(setup["split"].read_text())
    assert a["file_names"] == b["file_names"] and a["file_names"] != c["file_names"]
    assert len(a["file_names"]) == 24 and a["file_names"] == sorted(a["file_names"])
    assert set(a["file_names"]) <= set(split["train"])
    assert not set(a["file_names"]) & (set(split["val"]) | set(split["test"]))
    assert len(a["per_class_selected"]) == len(a["train_class_counts"])  # every train class represented
    assert a["split_sha256"] and "train" == a["split"]
    assert allocate_per_class({0: 100, 1: 2, 5: 10}, 10) == {0: 8, 1: 1, 5: 1}


def test_calibration_dataset_uses_eval_transform(setup, tmp_path):
    from semdefect.quant.calibration import calibration_dataset, write_calibration_ids

    rec = write_calibration_ids(setup["csv"], setup["root"], setup["split"], tmp_path / "ids.json", 8)
    ds = calibration_dataset(setup["csv"], setup["root"], setup["split"], rec["file_names"], 32)
    x0, _ = ds[0]
    assert tuple(x0.shape) == (3, 32, 32)
    assert torch.equal(x0, ds[0][0])  # no random augmentation
    assert float(x0.min()) < 0.0  # normalized, not raw [0,1]


def test_load_student_strict_and_pretrained_false(setup, tmp_path, monkeypatch):
    from semdefect.common.checkpoint import CheckpointError
    import semdefect.distill as distill
    from semdefect.quant.workflow import load_student

    seen = {}
    real = distill.build_student

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(distill, "build_student", spy)
    load_student(setup["ckpt"])
    assert seen["pretrained"] is False
    bad = tmp_path / "bad.pt"
    sd = torch.load(setup["ckpt"], weights_only=False)
    sd["student_state_dict"].pop(next(iter(sd["student_state_dict"])))
    torch.save(sd, bad)
    with pytest.raises(CheckpointError):
        load_student(bad)
    with pytest.raises(CheckpointError):
        load_student(setup["ckpt"], model_name="resnet18")


def test_ptq_qat_control_labels_and_exports(setup):
    from semdefect.common.checkpoint import read_checkpoint
    from semdefect.quant import workflow as wf

    out = setup["dir"] / "export"
    spec = wf.DataSpec(str(setup["csv"]), str(setup["root"]), str(setup["split"]), 32)
    ptq = wf.run_ptq_export(setup["ckpt"], spec, out, n_calib=16, seed=42)
    assert ptq["label"] == "ptq_calibrated" and ptq["training_steps"] == 0
    assert (out / "student_qdq_ptq.onnx").is_file() and ptq["export"]["has_qdq"]
    assert (out / "calibration_ids.json").is_file()
    prov = json.loads((out / "provenance" / "ptq_export" / "provenance.json").read_text())
    assert prov["calibration_ids_sha256"] == ptq["calibration_ids"]["sha256"]

    cfg = wf.FinetuneConfig(steps=4, eval_every=2, batch_size=16, seed=42)
    qat = wf.run_finetune("qat", setup["ckpt"], spec, out, cfg, n_calib=16)
    ctl = wf.run_finetune("fp32_control", setup["ckpt"], spec, out, cfg, n_calib=16)
    assert qat["label"] == "qat_trained" and ctl["label"] == "fp32_control"
    assert qat["steps"] == ctl["steps"] == 4 and qat["loss"] == ctl["loss"] == "ce"
    assert qat["best_step"] in (2, 4) and qat["eval_split"] == "val"
    # step 0 of QAT is exactly the PTQ starting point
    assert qat["history"][0]["step"] == 0
    sd, meta, key = read_checkpoint(out / "qat_trained" / "best.pt")
    assert key == "qat_state_dict" and meta["label"] == "qat_trained" and meta["steps"] == 4
    assert meta["calibration_ids_sha256"] == ptq["calibration_ids"]["sha256"]
    assert read_checkpoint(out / "fp32_control" / "best.pt")[2] == "student_state_dict"
    qx = wf.run_qat_export(out / "qat_trained" / "best.pt", out)
    assert qx["label"] == "qat_trained" and (out / "student_qdq_qat.onnx").is_file() and qx["export"]["has_qdq"]


def test_eval_onnx_script_defaults_to_val(setup):
    from semdefect.quant import workflow as wf

    out = setup["dir"] / "export_eval"
    wf.run_export_fp32(setup["ckpt"], out)
    spec = importlib.util.spec_from_file_location("eval_onnx", ROOT / "scripts" / "eval_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc = mod.main(["--onnx", str(out / "student_fp32.onnx"), "--csv", str(setup["csv"]), "--root", str(setup["root"]),
                   "--split-file", str(setup["split"]), "--label", "fp32", "--out", str(out / "ev")])
    assert rc == 0
    m = json.loads((out / "ev" / "metrics.json").read_text())
    n_val = len(json.loads(setup["split"].read_text())["val"])
    assert m["split"] == "val" and m["n_images"] == n_val and m["img_size"] == 32
    assert "macro_f1_4" in m and len(m["per_class"]) == 6 and m["provider"] == "CPUExecutionProvider"
    assert (out / "ev" / "provenance.json").is_file()
    assert mod.main(["--onnx", str(out / "missing.onnx")]) == 2


def test_canonical_engines_and_sbatch_consistency():
    from semdefect.quant.export import canonical_engines

    engines = canonical_engines("results/export_effb0")
    names = {Path(e["engine"]).name for e in engines}
    assert all(n.endswith(".engine") for n in names)
    for e in engines:
        if e["engine"].endswith("_b64.engine"):
            assert (e["opt_batch"], e["max_batch"]) == (64, 64) and "--maxShapes=input:64x3x224x224" in e["command"]
        else:
            assert (e["min_batch"], e["opt_batch"], e["max_batch"]) == (1, 1, 1)
    quant = (ROOT / "scripts/slurm/quant_export_trt.sbatch").read_text()
    bench = (ROOT / "scripts/slurm/bench_all.sbatch").read_text()
    assert ".plan" not in quant and ".plan" not in bench
    assert "trt-commands" in quant and "state.get(" not in quant
    # every engine bench_all expands to must exist in the canonical set
    precs = re.search(r"for prec in ([a-z0-9_ ]+); do", bench).group(1).split()
    for prec in precs:
        for b in ("b64", "b1"):
            assert f"student_{prec}_{b}.engine" in names
