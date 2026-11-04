"""One-epoch distillation on random tensors writes the expected artifacts."""
import csv
import json

import pytest
import torch
from torch.utils.data import TensorDataset

from semdefect.distill import build_student, distill, run_sweep
from semdefect.distill.train import apply_override, load_cfg


@pytest.fixture(scope="module")
def tiny_data():
    g = torch.Generator().manual_seed(0)
    x_tr = torch.randn(24, 3, 32, 32, generator=g)
    y_tr = torch.randint(0, 6, (24,), generator=g)
    x_va = torch.randn(12, 3, 32, 32, generator=g)
    y_va = torch.randint(0, 6, (12,), generator=g)
    return TensorDataset(x_tr, y_tr), TensorDataset(x_va, y_va)


def _cfg(tmp_path, **kw):
    cfg = {
        "data": {"split_file": None},
        "run_name": "smoke",
        "results_dir": str(tmp_path / "results"),
        "seed": 42,
        "epochs": 1,
        "batch_size": 8,
        "img_size": 32,
        "amp": False,
        "device": "cpu",
        "num_workers": 0,
        "log_every": 0,
        "student": {"name": "resnet18", "pretrained": False},
        "teacher": {"name": "resnet18", "source": "timm"},
    }
    cfg.update(kw)
    return cfg


def test_distill_one_epoch_writes_metrics(tmp_path, tiny_data):
    train_ds, val_ds = tiny_data
    torch.set_num_threads(2)
    teacher = build_student("resnet18", pretrained=False, img_size=32)
    student = build_student("resnet18", pretrained=False, img_size=32)
    cfg = _cfg(tmp_path, class_weights="balanced")
    metrics = distill(cfg, teacher, student, train_ds, val_ds)

    out = tmp_path / "results" / "smoke"
    assert (out / "best.pt").exists()
    assert (out / "config.yaml").exists()
    on_disk = json.loads((out / "metrics.json").read_text())
    for key in ("macro_f1", "macro_f1_4", "teacher_macro_f1", "teacher_macro_f1_4", "macro_f1_drop_points",
                "per_class", "student_params", "history", "val_loss"):
        assert key in on_disk
    assert on_disk["macro_f1"] == pytest.approx(metrics["macro_f1"])
    # the drop is the VAL four-class drop (the accuracy target metric)
    assert on_disk["macro_f1_drop_split"] == "val" and on_disk["macro_f1_drop_metric"] == "macro_f1_4"
    assert abs(on_disk["macro_f1_drop_points"] - 100.0 * (on_disk["teacher_macro_f1_4"] - on_disk["macro_f1_4"])) < 1e-6
    assert abs(on_disk["macro_f1_6_drop_points"] - 100.0 * (on_disk["teacher_macro_f1"] - on_disk["macro_f1"])) < 1e-6
    assert on_disk["top_level_split"] == "val" and on_disk["selection_metric"] == "val_macro_f1_4"
    assert on_disk["best_epoch"] == 1 and on_disk["best_epoch_is_last"] is True
    assert on_disk["test_evaluated"] is False and "test" not in on_disk
    assert (out / "provenance.json").exists()
    assert len(on_disk["per_class"]) == 6
    assert len(on_disk["history"]) == 1
    # teacher stayed frozen
    assert all(not p.requires_grad for p in teacher.parameters())
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert "student_state_dict" in ckpt


def test_distill_with_cached_logits_and_ofa_lite(tmp_path, tiny_data):
    train_ds, val_ds = tiny_data
    teacher = build_student("resnet18", pretrained=False, img_size=32)
    student = build_student("resnet18", pretrained=False, img_size=32)
    cfg = _cfg(tmp_path, run_name="cached", cache_teacher_logits=True, beta=0.2)
    metrics = distill(cfg, teacher, student, train_ds, val_ds)
    assert metrics["cache_teacher_logits"] is True
    assert metrics["history"][0]["train_aux_kl"] >= 0.0
    ckpt = torch.load(tmp_path / "results" / "cached" / "best.pt", map_location="cpu", weights_only=False)
    assert "aux_head_state_dict" in ckpt


def test_sweep_writes_summary_with_two_rows(tmp_path, tiny_data):
    train_ds, val_ds = tiny_data
    teacher = build_student("resnet18", pretrained=False, img_size=32)
    cfg = _cfg(tmp_path, run_name="sweep")
    rows = run_sweep(
        cfg, teacher, lambda: build_student("resnet18", pretrained=False, img_size=32),
        train_ds, val_ds, temperatures=[2.0, 8.0], alphas=[0.7],
    )
    assert len(rows) == 2
    summary = tmp_path / "results" / "sweep" / "sweep_summary.csv"
    with open(summary) as f:
        read = list(csv.DictReader(f))
    assert len(read) == 2
    assert {r["temperature"] for r in read} == {"2.0", "8.0"}
    assert (tmp_path / "results" / "sweep" / "T2_a0.7" / "metrics.json").exists()
    assert (tmp_path / "results" / "sweep" / "T8_a0.7" / "metrics.json").exists()


def test_config_loading_and_overrides():
    cfg = load_cfg("configs/distill_smoke.yaml", ["epochs=3", "student.name=efficientnet_b0", "sweep.alpha=[0.5,0.9]"])
    assert cfg["epochs"] == 3
    assert cfg["student"]["name"] == "efficientnet_b0"
    assert cfg["sweep"]["alpha"] == [0.5, 0.9]
    assert cfg["teacher"]["source"] == "timm"
    for name in ("distill_effb0", "distill_mobilevit"):
        c = load_cfg(f"configs/{name}.yaml")
        assert c["img_size"] == 224 and c["batch_size"] == 64 and c["epochs"] == 30 and c["seed"] == 42
        assert c["sweep"]["temperature"] == [2.0, 4.0, 8.0] and c["sweep"]["alpha"] == [0.5, 0.7, 0.9]
    with pytest.raises(ValueError):
        apply_override({}, "novalue")
