"""Config-driven teacher fine-tuning.

CLI:
    python -m semdefect.teacher.train --config configs/teacher_dinov2.yaml --set train.epochs=1 --set run_name=x

Library:
    train_teacher(cfg: dict, train_ds, val_ds) -> dict   (used by tests with tiny TensorDatasets)

Writes results/<run_name>/{provenance.json, best.pt, metrics.json, config.yaml, history.json}.
Default run_name is teacher_dinov2_224, so the default checkpoint is results/teacher_dinov2_224/best.pt
(semdefect.common.paths.TEACHER_CKPT), the path distill, profile and bench consume.

Model selection: best epoch by VAL four-class macro-F1 (macro_f1_4), tie-break lower val loss. The
top-level `macro_f1` / `accuracy` / `macro_f1_4` keys in metrics.json are VAL metrics of the selected
epoch (`top_level_split: "val"`). The test split is held out: it is evaluated only when the config sets
`eval.test: true` (CLI: `--eval-test`), which is meant for the final evaluation only.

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
from semdefect.common.paths import REAL_CSV, REAL_DATA_ROOT, SPLIT_FILE, TEACHER_RUN
from semdefect.common.provenance import write_provenance
from semdefect.common.seed import seed_everything

from .model import build_teacher, param_groups

DEFAULT_CFG: dict[str, Any] = {
    "run_name": TEACHER_RUN,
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
        "csv_path": REAL_CSV,
        "root": REAL_DATA_ROOT,
        "split_file": SPLIT_FILE,
        "num_workers": 4,
    },
    # The test split is held out. Set eval.test=true (CLI --eval-test) for the final evaluation only.
    "eval": {"test": False},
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


def _f1_key(v: float) -> float:
    """NaN-safe selection score (NaN ranks below every real value)."""
    return -math.inf if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def is_better(f1_4: float, loss: float, best_f1_4: float, best_loss: float) -> bool:
    """Selection rule: higher val macro_f1_4; on an exact tie, lower val loss."""
    a, b = _f1_key(f1_4), _f1_key(best_f1_4)
    if a != b:
        return a > b
    return float(loss) < float(best_loss)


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
    """Fine-tune a teacher on `train_ds`, select by val macro_f1_4 (tie-break val loss).

    `test_ds` is scored only when `cfg["eval"]["test"]` is true; passing a test set without that flag
    raises, so no default code path can touch the held-out split by accident.
    Returns the metrics dict that is also written to results/<run_name>/metrics.json.
    """
    cfg = deep_update(DEFAULT_CFG, cfg)
    seed_everything(int(cfg["seed"]))
    eval_test = bool(cfg.get("eval", {}).get("test", False))
    if test_ds is not None and not eval_test:
        raise ValueError("test_ds was given but eval.test is false; the test split is held out. "
                         "Set eval.test=true (CLI --eval-test) for the final evaluation only.")
    device = _device(cfg)
    mcfg, tcfg = cfg["model"], cfg["train"]
    num_classes = int(mcfg["num_classes"])
    out_dir = Path(cfg["results_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    import yaml

    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    write_provenance(out_dir, split_file=cfg["data"].get("split_file"), checkpoints=[],
                     extra={"run_kind": "teacher_train", "run_name": cfg["run_name"],
                            "flags": {"eval_test": eval_test, "model": mcfg["name"],
                                      "pretrained": bool(mcfg["pretrained"]), "img_size": int(mcfg["img_size"]),
                                      "amp": bool(tcfg["amp"]), "seed": int(cfg["seed"])}})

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
    timm_name = getattr(model, "semdefect_timm_name", mcfg["name"])

    history: list[dict] = []
    best_f1_4, best_loss, best_epoch = -math.inf, math.inf, -1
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
            "val_macro_f1_4": val["macro_f1_4"],
            "val_macro_f1": val["macro_f1"],
            "val_accuracy": val["accuracy"],
            "val_per_class_f1": per_class_f1,
            "epoch_time_s": round(time.time() - te, 2),
        }
        history.append(rec)
        print(f"[epoch {epoch + 1}/{epochs}] train_loss={train_loss:.4f} val_loss={val['loss']:.4f} "
              f"val_macro_f1_4={val['macro_f1_4']:.4f} val_macro_f1={val['macro_f1']:.4f} "
              f"val_acc={val['accuracy']:.4f} per_class_f1={per_class_f1} ({rec['epoch_time_s']}s)", flush=True)

        if is_better(val["macro_f1_4"], val["loss"], best_f1_4, best_loss):
            best_f1_4, best_loss, best_epoch = val["macro_f1_4"], val["loss"], epoch + 1
            torch.save(
                {"model": model.state_dict(), "epoch": epoch + 1, "val_macro_f1_4": best_f1_4,
                 "val_macro_f1": val["macro_f1"], "val_loss": best_loss, "selection_metric": "val_macro_f1_4",
                 "config": cfg, "timm_name": timm_name, "model_name": mcfg["name"],
                 "img_size": int(mcfg["img_size"]), "num_classes": num_classes},
                out_dir / "best.pt",
            )
        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    # Reload best and produce final metrics (val; test only when eval.test is set).
    if (out_dir / "best.pt").exists():
        state = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
    val_final = evaluate(model, val_loader, device, amp=amp, num_classes=num_classes)
    best_is_last = best_epoch == epochs and epochs > 0
    if best_is_last:
        # Valid outcome (the val score was still improving); informational only.
        print(f"info: best epoch is the last epoch ({best_epoch}); more epochs might still help", flush=True)
    metrics: dict[str, Any] = {
        "run_name": cfg["run_name"],
        "model": timm_name,
        "img_size": int(mcfg["img_size"]),
        "device": str(device),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_epoch_is_last": bool(best_is_last),
        "selection_metric": "val_macro_f1_4",
        "selection_tie_break": "val_loss",
        "top_level_split": "val",
        "train_time_s": round(time.time() - t0, 2),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "macro_f1_4": val_final["macro_f1_4"],
        "macro_f1": val_final["macro_f1"],
        "accuracy": val_final["accuracy"],
        "per_class": val_final["per_class"],
        "val": val_final,
        "test_evaluated": False,
        "history": history,
    }
    if eval_test and test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
        metrics["test"] = evaluate(model, test_loader, device, amp=amp, num_classes=num_classes)
        metrics["test_evaluated"] = True
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"best val macro_f1_4={best_f1_4:.4f} (val macro_f1={val_final['macro_f1']:.4f}) at epoch {best_epoch}; "
          f"wrote {out_dir / 'metrics.json'}", flush=True)
    return metrics


# ----------------------------------------------------------------------------- CLI
def build_transforms(img_size: int, train: bool):
    """ImageNet-normalised transforms (DINOv2 expects ImageNet mean/std).

    Delegates to the data module's pipeline, which includes ToTensor: the dataset hands
    the transform a PIL image, so the earlier local version (Resize + Normalize with no
    ToTensor) failed on the first batch. Found by the 2026-11-03 synthetic CPU smoke run.
    """
    from semdefect.data import build_transforms as _data_transforms

    return _data_transforms(img_size, train=train, channels=3)


def check_inputs(cfg: dict) -> None:
    """Fail before any compute if the data root, CSV or split file is wrong."""
    from semdefect.common.paths import check_data_root

    d = cfg["data"]
    check_data_root(d["csv_path"], d["root"])
    if d.get("split_file") and not Path(d["split_file"]).is_file():
        raise FileNotFoundError(f"split file not found: {d['split_file']} (canonical: {SPLIT_FILE}; "
                                f"create it with semdefect.data.splits.make_splits)")


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Fine-tune the teacher (DINOv2 ViT-B/14 by default).")
    parser.add_argument("--config", type=str, default=None, help="YAML config under configs/")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. train.epochs=1")
    parser.add_argument("--eval-test", action="store_true",
                        help="also score the held-out test split (final evaluation only; sets eval.test=true)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.eval_test:
        cfg.setdefault("eval", {})["test"] = True
    seed_everything(int(cfg["seed"]))
    print("config:", json.dumps(cfg, indent=2), flush=True)
    check_inputs(cfg)

    # Lazy import: workstream 1 owns semdefect.data; keep this module importable without it.
    from semdefect.data import CarinthiaDataset

    d, img = cfg["data"], int(cfg["model"]["img_size"])
    mk = lambda split, train: CarinthiaDataset(  # noqa: E731
        d["csv_path"], d["root"], split_file=d["split_file"], split=split, transform=build_transforms(img, train)
    )
    train_ds, val_ds = mk("train", True), mk("val", False)
    test_ds = mk("test", False) if cfg["eval"].get("test", False) else None
    return train_teacher(cfg, train_ds, val_ds, test_ds=test_ds)


if __name__ == "__main__":
    main()
