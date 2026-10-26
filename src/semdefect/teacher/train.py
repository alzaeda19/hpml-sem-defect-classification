"""Config-driven teacher fine-tuning.

CLI:
    python -m semdefect.teacher.train --config configs/teacher_dinov2.yaml --set train.epochs=1 --set run_name=x

Library:
    train_teacher(cfg: dict, train_ds, val_ds) -> dict   (used by tests with tiny TensorDatasets)

Writes results/<run_name>/{best.pt, metrics.json, config.yaml, history.json}.
`semdefect.data` is imported lazily inside `main()` so this module imports cleanly while
workstream 1 is still writing the data package.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from semdefect import CLASS_NAMES, NUM_CLASSES
from semdefect.common.metrics import classification_report
from semdefect.common.seed import seed_everything

from .model import build_teacher, param_groups

DEFAULT_CFG: dict[str, Any] = {
    "run_name": "teacher_run",
    "seed": 42,
    "results_dir": "results",
    "model": {
        "name": "dinov2_vitb14",
        "num_classes": NUM_CLASSES,
        "pretrained": True,
        "img_size": 224,
        "drop_path": 0.1,
        "grad_checkpointing": False,
    },
    "data": {
        "csv_path": "data/carinthia.csv",
        "root": ".",
        "split_file": "data/splits_seed42.json",
        "num_workers": 4,
    },
    "train": {
        "epochs": 15,
        "batch_size": 32,
        "lr_head": 1e-4,
        "lr_backbone": 1e-5,
        "weight_decay": 0.05,
        "warmup_epochs": 1,
        "min_lr_ratio": 0.01,
        "label_smoothing": 0.0,
        "class_balanced": False,
        "grad_clip": 1.0,
        "amp": True,  # bf16 autocast, only active on CUDA
        "log_every": 20,
    },
}


# ----------------------------------------------------------------------------- config utils
def deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(value: str) -> Any:
    """Parse a --set value: YAML scalar semantics (ints, floats, bools, null, strings)."""
    import yaml

    for cast in (int, float):  # YAML 1.1 does not treat "5e-4" as a float, so try numbers first
        try:
            return cast(value)
        except ValueError:
            pass
    try:
        return yaml.safe_load(value)
    except Exception:
        return value


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got '{item}'")
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(value)
    return cfg


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    import yaml

    cfg = copy.deepcopy(DEFAULT_CFG)
    if path is not None:
        with open(path) as f:
            cfg = deep_update(cfg, yaml.safe_load(f) or {})
    return apply_overrides(cfg, overrides or [])


# ----------------------------------------------------------------------------- helpers
def _device(cfg: dict) -> torch.device:
    want = cfg.get("device", "auto")
    if want == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(want)


def _labels_of(ds: Dataset) -> np.ndarray:
    """Collect integer labels without decoding images when possible."""
    for attr in ("labels", "targets"):
        if hasattr(ds, attr):
            return np.asarray(getattr(ds, attr), dtype=np.int64)
    if hasattr(ds, "tensors") and len(ds.tensors) >= 2:  # TensorDataset
        return ds.tensors[1].cpu().numpy().astype(np.int64)
    return np.asarray([int(ds[i][1]) for i in range(len(ds))], dtype=np.int64)


def class_weights_from_counts(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1. Unseen classes get the max weight."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    safe = np.where(counts > 0, counts, np.nan)
    w = 1.0 / safe
    w = np.where(np.isnan(w), np.nanmax(w), w)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def cosine_with_warmup(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / denom)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    import contextlib

    return contextlib.nullcontext()


# ----------------------------------------------------------------------------- evaluate
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = False,
             num_classes: int = NUM_CLASSES, class_names: list[str] | None = None) -> dict:
    """Run the model over `loader`; return classification_report(...).as_dict() plus loss."""
    model.eval()
    ys, ps, losses = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(x)
        losses.append(F.cross_entropy(logits.float(), y).item() * y.numel())
        ys.append(y.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(ys) if ys else np.zeros(0, dtype=np.int64)
    y_pred = np.concatenate(ps) if ps else np.zeros(0, dtype=np.int64)
    rep = classification_report(y_true, y_pred, num_classes, class_names or CLASS_NAMES[:num_classes]).as_dict()
    rep["loss"] = float(sum(losses) / max(1, len(y_true)))
    rep["num_samples"] = int(len(y_true))
    return rep


# ----------------------------------------------------------------------------- train
def train_teacher(cfg: dict, train_ds: Dataset, val_ds: Dataset, test_ds: Dataset | None = None,
                  model: nn.Module | None = None) -> dict:
    """Fine-tune a teacher on `train_ds`, select by val macro-F1, optionally score `test_ds`.

    Returns the metrics dict that is also written to results/<run_name>/metrics.json.
    """
    cfg = deep_update(DEFAULT_CFG, cfg)
    seed_everything(int(cfg["seed"]))
    device = _device(cfg)
    mcfg, tcfg = cfg["model"], cfg["train"]
    num_classes = int(mcfg["num_classes"])
    out_dir = Path(cfg["results_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    import yaml

    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    if model is None:
        model = build_teacher(
            name=mcfg["name"], num_classes=num_classes, pretrained=bool(mcfg["pretrained"]),
            img_size=int(mcfg["img_size"]), drop_path=float(mcfg["drop_path"]),
            grad_checkpointing=bool(mcfg["grad_checkpointing"]),
        )
    model.to(device)

    nw = int(cfg["data"].get("num_workers", 0))
    pin = device.type == "cuda"
    bs = int(tcfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

    weights = None
    if tcfg["class_balanced"]:
        weights = class_weights_from_counts(_labels_of(train_ds), num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(tcfg["label_smoothing"]))

    groups = param_groups(model, float(tcfg["lr_head"]), float(tcfg["lr_backbone"]), float(tcfg["weight_decay"]))
    optimizer = torch.optim.AdamW(groups)
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    epochs = int(tcfg["epochs"])
    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(float(tcfg["warmup_epochs"]) * steps_per_epoch)
    amp = bool(tcfg["amp"]) and device.type == "cuda"

    history: list[dict] = []
    best_f1, best_epoch = -1.0, -1
    step = 0
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        running, seen = 0.0, 0
        te = time.time()
        for i, (x, y) in enumerate(train_loader):
            scale = cosine_with_warmup(step, total_steps, warmup_steps, float(tcfg["min_lr_ratio"]))
            for g, base in zip(optimizer.param_groups, base_lrs):
                g["lr"] = base * scale
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with _autocast(device, amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            optimizer.step()
            running += loss.item() * y.numel()
            seen += y.numel()
            step += 1
            if tcfg["log_every"] and (i + 1) % int(tcfg["log_every"]) == 0:
                print(f"epoch {epoch + 1}/{epochs} step {i + 1}/{steps_per_epoch} loss {loss.item():.4f} lr_scale {scale:.3f}", flush=True)

        train_loss = running / max(1, seen)
        val = evaluate(model, val_loader, device, amp=amp, num_classes=num_classes)
        per_class_f1 = {k: round(v["f1"], 4) for k, v in val["per_class"].items()}
        rec = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "val_loss": val["loss"],
            "val_macro_f1": val["macro_f1"],
            "val_accuracy": val["accuracy"],
            "val_per_class_f1": per_class_f1,
            "epoch_time_s": round(time.time() - te, 2),
        }
        history.append(rec)
        print(f"[epoch {epoch + 1}/{epochs}] train_loss={train_loss:.4f} val_macro_f1={val['macro_f1']:.4f} "
              f"val_acc={val['accuracy']:.4f} per_class_f1={per_class_f1} ({rec['epoch_time_s']}s)", flush=True)

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch + 1
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "val_macro_f1": best_f1, "config": cfg,
                 "timm_name": getattr(model, "semdefect_timm_name", mcfg["name"])},
                out_dir / "best.pt",
            )
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    # Reload best and produce final metrics (val, and test if given).
    if (out_dir / "best.pt").exists():
        state = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    val_final = evaluate(model, val_loader, device, amp=amp, num_classes=num_classes)
    metrics: dict[str, Any] = {
        "run_name": cfg["run_name"],
        "model": getattr(model, "semdefect_timm_name", mcfg["name"]),
        "img_size": int(mcfg["img_size"]),
        "device": str(device),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_time_s": round(time.time() - t0, 2),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "macro_f1": val_final["macro_f1"],
        "accuracy": val_final["accuracy"],
        "per_class": val_final["per_class"],
        "val": val_final,
        "history": history,
    }
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
        metrics["test"] = evaluate(model, test_loader, device, amp=amp, num_classes=num_classes)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"best val macro_f1={best_f1:.4f} at epoch {best_epoch}; wrote {out_dir / 'metrics.json'}", flush=True)
    return metrics


# ----------------------------------------------------------------------------- CLI
def build_transforms(img_size: int, train: bool):
    """Standard ImageNet-normalised transforms (DINOv2 expects ImageNet mean/std)."""
    from torchvision import transforms as T

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if train:
        return T.Compose([
            T.Resize((img_size, img_size), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.Normalize(mean, std),
        ])
    return T.Compose([T.Resize((img_size, img_size), antialias=True), T.Normalize(mean, std)])


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Fine-tune the teacher (DINOv2 ViT-B/14 by default).")
    parser.add_argument("--config", type=str, default=None, help="YAML config under configs/")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. train.epochs=1")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    seed_everything(int(cfg["seed"]))
    print("config:", json.dumps(cfg, indent=2), flush=True)

    # Lazy import: workstream 1 owns semdefect.data; keep this module importable without it.
    from semdefect.data import CarinthiaDataset

    d, img = cfg["data"], int(cfg["model"]["img_size"])
    mk = lambda split, train: CarinthiaDataset(  # noqa: E731
        d["csv_path"], d["root"], split_file=d["split_file"], split=split, transform=build_transforms(img, train)
    )
    train_ds, val_ds, test_ds = mk("train", True), mk("val", False), mk("test", False)
    return train_teacher(cfg, train_ds, val_ds, test_ds=test_ds)


if __name__ == "__main__":
    main()
