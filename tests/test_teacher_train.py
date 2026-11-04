"""One-epoch teacher training on a tiny random TensorDataset (CPU, no network, no data module)."""
import json

import torch
from torch.utils.data import TensorDataset

from semdefect.teacher import train_teacher
from semdefect.teacher.train import apply_overrides, class_weights_from_counts, cosine_with_warmup, load_config


def _tiny(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 32, 32, generator=g)
    y = torch.arange(n) % 6
    return TensorDataset(x, y)


def test_one_epoch_resnet18_writes_outputs(tmp_path):
    cfg = {
        "run_name": "t_smoke",
        "results_dir": str(tmp_path),
        "seed": 0,
        "model": {"name": "resnet18", "pretrained": False, "img_size": 32, "drop_path": 0.0},
        "data": {"num_workers": 0, "split_file": None},
        "eval": {"test": True},
        "train": {"epochs": 1, "batch_size": 8, "lr_head": 1e-3, "lr_backbone": 1e-3, "warmup_epochs": 0,
                  "class_balanced": True, "label_smoothing": 0.1, "amp": False, "log_every": 0},
    }
    metrics = train_teacher(cfg, _tiny(24, 0), _tiny(12, 1), test_ds=_tiny(6, 2))
    out = tmp_path / "t_smoke"
    assert (out / "best.pt").exists()
    assert (out / "config.yaml").exists()
    m = json.loads((out / "metrics.json").read_text())
    assert "macro_f1" in m and "per_class" in m and "macro_f1_4" in m
    assert m["top_level_split"] == "val" and m["selection_metric"] == "val_macro_f1_4"
    assert m["macro_f1_4"] == m["val"]["macro_f1_4"] and "val_macro_f1_4" in m["history"][0]
    assert m["best_epoch_is_last"] is True  # 1 epoch: best == last is valid, not an error
    assert m["test_evaluated"] is True
    assert (out / "provenance.json").exists()
    assert set(m["per_class"]) == {"c1", "c2", "c3", "c4", "c5", "c6_no_defect"}
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert m["best_epoch"] == 1 and len(m["history"]) == 1
    assert "test" in m and m["test"]["num_samples"] == 6
    assert metrics["macro_f1"] == m["macro_f1"]
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert "model" in ckpt and ckpt["epoch"] == 1


def test_class_weights_inverse_frequency():
    w = class_weights_from_counts(torch.tensor([0, 0, 0, 1, 2, 2]).numpy(), 4)
    assert w.shape == (4,)
    assert w[1] > w[2] > w[0]
    assert w[3] == w.max()  # unseen class gets the max weight
    assert abs(w.mean().item() - 1.0) < 1e-6


def test_cosine_schedule_shape():
    assert cosine_with_warmup(0, 100, 10, 0.0) == 0.1
    assert abs(cosine_with_warmup(10, 100, 10, 0.0) - 1.0) < 1e-9
    assert cosine_with_warmup(100, 100, 10, 0.01) < 0.02


def test_config_overrides(tmp_path):
    from pathlib import Path

    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "teacher_smoke.yaml"
    cfg = load_config(cfg_path, ["train.epochs=3", "model.name=tiny", "train.amp=false"])
    assert cfg["train"]["epochs"] == 3 and cfg["model"]["name"] == "tiny" and cfg["train"]["amp"] is False
    cfg2 = apply_overrides(cfg, ["train.lr_head=5e-4"])
    assert cfg2["train"]["lr_head"] == 5e-4


def test_train_module_imports_without_data_package():
    import importlib

    mod = importlib.import_module("semdefect.teacher.train")
    assert hasattr(mod, "main") and hasattr(mod, "train_teacher")
