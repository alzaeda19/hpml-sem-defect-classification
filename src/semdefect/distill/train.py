"""Distillation training loop and CLI.

Usage (real run, on the cluster):

    python -m semdefect.distill.train --config configs/distill_effb0.yaml \
        --teacher-ckpt results/teacher_dinov2/best.pt --set epochs=30

    python -m semdefect.distill.train --config configs/distill_effb0.yaml \
        --teacher-ckpt results/teacher_dinov2/best.pt --sweep \
        --temperatures 2,4,8 --alphas 0.5,0.7,0.9

Every run writes ``results/<run_name>/{best.pt, metrics.json, config.yaml}``. A sweep
writes one results dir per (T, alpha) pair plus ``results/<run_name>/sweep_summary.csv``.

The library entry point is ``distill(cfg, teacher, student, train_ds, val_ds)``; the
data and teacher packages (workstreams 1 and 2) are imported lazily inside ``main``
only, so this module and its tests never depend on them.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from semdefect import CLASS_NAMES, NUM_CLASSES
from semdefect.common import classification_report, macro_f1_drop, seed_everything

from .losses import OFALiteHead, infer_feature_dim, kd_loss, student_forward_with_feature
from .student import build_student, count_params, estimate_macs

log = logging.getLogger(__name__)

DEFAULT_CFG: dict[str, Any] = {
    "run_name": "distill",
    "results_dir": "results",
    "seed": 42,
    "epochs": 30,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 0.05,
    "warmup_epochs": 1,
    "min_lr_ratio": 0.01,
    "temperature": 4.0,
    "alpha": 0.7,
    "beta": 0.0,  # OFA-lite weight; 0 disables the auxiliary head
    "class_weights": None,  # None, "balanced", or a list of NUM_CLASSES floats
    "cache_teacher_logits": False,  # only valid when train_ds has NO augmentation
    "num_workers": 0,
    "device": "auto",
    "amp": True,  # bf16 autocast on CUDA only
    "img_size": 224,
    "grad_clip": 1.0,
    "log_every": 20,
    "student": {"name": "efficientnet_b0", "pretrained": True},
    "teacher": {"name": "dinov2_vitb14", "source": "semdefect.teacher"},
    "data": {"csv_path": "data/carinthia.csv", "root": "data", "split_file": "data/splits_seed42.json"},
    "sweep": {"temperature": [2.0, 4.0, 8.0], "alpha": [0.5, 0.7, 0.9]},
}


# ----------------------------------------------------------------------------- helpers


def merge_cfg(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_cfg(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_cfg(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULT_CFG)
    if path is not None:
        with open(path) as f:
            cfg = merge_cfg(cfg, yaml.safe_load(f) or {})
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg: dict, item: str) -> None:
    """Apply ``--set key=value`` (dotted keys allowed; value parsed as YAML)."""
    if "=" not in item:
        raise ValueError(f"--set expects key=value, got {item!r}")
    key, raw = item.split("=", 1)
    value = yaml.safe_load(raw)
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class _IndexedDataset(Dataset):
    """Wraps a dataset so each item also returns its index (for the teacher-logit cache)."""

    def __init__(self, ds: Dataset):
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        x, y = self.ds[i]
        return x, y, i


def _labels_of(ds: Dataset) -> list[int]:
    if hasattr(ds, "labels"):
        return [int(v) for v in ds.labels]
    if hasattr(ds, "targets"):
        return [int(v) for v in ds.targets]
    if hasattr(ds, "tensors") and len(ds.tensors) >= 2:  # TensorDataset
        return [int(v) for v in ds.tensors[1].tolist()]
    return [int(ds[i][1]) for i in range(len(ds))]


def resolve_class_weights(spec: Any, train_ds: Dataset, num_classes: int = NUM_CLASSES) -> torch.Tensor | None:
    if spec is None or spec is False:
        return None
    if spec == "balanced":
        counts = torch.bincount(torch.tensor(_labels_of(train_ds)), minlength=num_classes).float()
        w = counts.sum() / (num_classes * counts.clamp(min=1.0))
        return w
    w = torch.tensor([float(v) for v in spec])
    if w.numel() != num_classes:
        raise ValueError(f"class_weights must have {num_classes} entries, got {w.numel()}")
    return w


def _autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type=device.type, enabled=False)


def cosine_with_warmup(step: int, total: int, warmup: int, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = (step - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> dict:
    model.eval()
    preds, trues = [], []
    for batch in loader:
        x, y = batch[0], batch[1]
        x = x.to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(x)
        preds.append(logits.argmax(dim=-1).cpu())
        trues.append(torch.as_tensor(y).cpu())
    y_pred = torch.cat(preds).numpy() if preds else torch.empty(0, dtype=torch.long).numpy()
    y_true = torch.cat(trues).numpy() if trues else torch.empty(0, dtype=torch.long).numpy()
    rep = classification_report(y_true, y_pred, NUM_CLASSES, CLASS_NAMES)
    return rep.as_dict()


@torch.no_grad()
def precompute_teacher_logits(teacher: nn.Module, ds: Dataset, device: torch.device, batch_size: int, amp: bool, num_workers: int = 0) -> torch.Tensor:
    """Teacher logits over ``ds`` in index order. Only meaningful if ``ds`` has no augmentation."""
    teacher.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        with _autocast(device, amp):
            out.append(teacher(x).float().cpu())
    return torch.cat(out) if out else torch.empty(0, NUM_CLASSES)


def _is_better(macro_f1: float, best: float) -> bool:
    return macro_f1 > best


# ----------------------------------------------------------------------------- main loop


def distill(
    cfg: dict,
    teacher: nn.Module,
    student: nn.Module,
    train_ds: Dataset,
    val_ds: Dataset,
    results_dir: str | Path | None = None,
) -> dict:
    """Train ``student`` to match frozen ``teacher`` on ``train_ds``; select on val macro-F1.

    Returns the metrics dict that was written to ``results/<run_name>/metrics.json``.
    """
    cfg = merge_cfg(DEFAULT_CFG, cfg)
    seed_everything(int(cfg["seed"]))
    device = pick_device(cfg["device"])
    amp = bool(cfg["amp"])
    out_dir = Path(results_dir) if results_dir is not None else Path(cfg["results_dir"]) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    log.info("distill run %s -> %s (device=%s)", cfg["run_name"], out_dir, device)

    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = student.to(device)

    T = float(cfg["temperature"])
    alpha = float(cfg["alpha"])
    beta = float(cfg.get("beta", 0.0))
    class_weights = resolve_class_weights(cfg.get("class_weights"), train_ds)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    # OFA-lite auxiliary head (approximation of One-for-All, see losses.py).
    aux_head: OFALiteHead | None = None
    if beta > 0:
        feat_dim = infer_feature_dim(student, int(cfg["img_size"]))
        if feat_dim is None:
            raise ValueError("beta > 0 but the student does not expose forward_features/forward_head")
        aux_head = OFALiteHead(feat_dim, NUM_CLASSES).to(device)

    bs = int(cfg["batch_size"])
    nw = int(cfg["num_workers"])
    cache = bool(cfg["cache_teacher_logits"])
    cached_logits: torch.Tensor | None = None
    if cache:
        log.warning(
            "cache_teacher_logits=True: teacher logits are computed ONCE on the train set as given. "
            "This is only correct when train_ds applies no random augmentation."
        )
        t0 = time.time()
        cached_logits = precompute_teacher_logits(teacher, train_ds, device, bs, amp, nw)
        log.info("cached %d teacher logit rows in %.1fs", cached_logits.shape[0], time.time() - t0)
    train_loader = DataLoader(
        _IndexedDataset(train_ds), batch_size=bs, shuffle=True, num_workers=nw, drop_last=False,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    params = list(student.parameters()) + (list(aux_head.parameters()) if aux_head is not None else [])
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    epochs = int(cfg["epochs"])
    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(float(cfg["warmup_epochs"]) * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: cosine_with_warmup(s, total_steps, warmup_steps, float(cfg["min_lr_ratio"]))
    )

    # Teacher reference on val (computed once; the teacher is frozen).
    teacher_val = evaluate(teacher, val_loader, device, amp)
    log.info("teacher val macro-F1 %.4f", teacher_val["macro_f1"])

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = -1
    best_val: dict | None = None
    step = 0
    t_start = time.time()
    for epoch in range(epochs):
        student.train()
        if aux_head is not None:
            aux_head.train()
        running = {"total": 0.0, "kl": 0.0, "ce": 0.0, "aux_kl": 0.0}
        n_batches = 0
        for x, y, idx in train_loader:
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y).to(device, non_blocking=True)
            with _autocast(device, amp):
                if cached_logits is not None:
                    t_logits = cached_logits[idx].to(device, non_blocking=True)
                else:
                    with torch.no_grad():
                        t_logits = teacher(x)
                if aux_head is not None:
                    s_logits, feat = student_forward_with_feature(student, x)
                    aux_logits = aux_head(feat)
                else:
                    s_logits, aux_logits = student(x), None
            loss, parts = kd_loss(
                s_logits, t_logits, y, temperature=T, alpha=alpha, class_weights=class_weights,
                aux_logits=aux_logits, beta=beta, return_parts=True,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]))
            opt.step()
            sched.step()
            step += 1
            n_batches += 1
            for k in running:
                running[k] += parts[k]
            if cfg["log_every"] and step % int(cfg["log_every"]) == 0:
                log.info("epoch %d step %d loss %.4f (kl %.4f ce %.4f aux %.4f) lr %.2e",
                         epoch, step, parts["total"], parts["kl"], parts["ce"], parts["aux_kl"], sched.get_last_lr()[0])
        val = evaluate(student, val_loader, device, amp)
        row = {
            "epoch": epoch,
            "train_loss": running["total"] / max(1, n_batches),
            "train_kl": running["kl"] / max(1, n_batches),
            "train_ce": running["ce"] / max(1, n_batches),
            "train_aux_kl": running["aux_kl"] / max(1, n_batches),
            "val_macro_f1": val["macro_f1"],
            "val_accuracy": val["accuracy"],
            "val_per_class_f1": {k: v["f1"] for k, v in val["per_class"].items()},
            "lr": sched.get_last_lr()[0],
            "elapsed_s": time.time() - t_start,
        }
        history.append(row)
        log.info("epoch %d val macro-F1 %.4f acc %.4f per-class %s", epoch, val["macro_f1"], val["accuracy"],
                 {k: round(v, 3) for k, v in row["val_per_class_f1"].items()})
        if _is_better(val["macro_f1"], best_f1):
            best_f1, best_epoch, best_val = val["macro_f1"], epoch, val
            ckpt = {
                "student_state_dict": student.state_dict(),
                "student_name": cfg["student"]["name"],
                "num_classes": NUM_CLASSES,
                "img_size": int(cfg["img_size"]),
                "epoch": epoch,
                "val_macro_f1": best_f1,
                "config": cfg,
            }
            if aux_head is not None:
                ckpt["aux_head_state_dict"] = aux_head.state_dict()
            torch.save(ckpt, out_dir / "best.pt")

    if best_val is None:  # epochs == 0
        best_val = evaluate(student, val_loader, device, amp)
        best_f1, best_epoch = best_val["macro_f1"], -1
        torch.save({"student_state_dict": student.state_dict(), "config": cfg}, out_dir / "best.pt")

    metrics = {
        "run_name": cfg["run_name"],
        "student": cfg["student"]["name"],
        "teacher": cfg["teacher"]["name"],
        "temperature": T,
        "alpha": alpha,
        "beta": beta,
        "img_size": int(cfg["img_size"]),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "macro_f1": float(best_f1),
        "accuracy": float(best_val["accuracy"]),
        "weighted_f1": float(best_val["weighted_f1"]),
        "per_class": best_val["per_class"],
        "confusion": best_val["confusion"],
        "teacher_macro_f1": float(teacher_val["macro_f1"]),
        "teacher_accuracy": float(teacher_val["accuracy"]),
        "teacher_per_class": teacher_val["per_class"],
        "macro_f1_drop_points": float(macro_f1_drop(teacher_val["macro_f1"], best_f1)),
        "student_params": count_params(student),
        "teacher_params": count_params(teacher),
        "student_macs": estimate_macs(student, int(cfg["img_size"])),
        "cache_teacher_logits": cache,
        "device": str(device),
        "train_time_s": time.time() - t_start,
        "history": history,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log.info("best epoch %d student macro-F1 %.4f vs teacher %.4f (drop %.2f points)",
             best_epoch, best_f1, teacher_val["macro_f1"], metrics["macro_f1_drop_points"])
    return metrics


SWEEP_COLUMNS = ["run_name", "temperature", "alpha", "beta", "macro_f1", "accuracy", "teacher_macro_f1",
                 "macro_f1_drop_points", "best_epoch", "student_params", "student_macs", "train_time_s"]


def run_sweep(
    cfg: dict,
    teacher: nn.Module,
    student_factory: Callable[[], nn.Module],
    train_ds: Dataset,
    val_ds: Dataset,
    temperatures: list[float] | None = None,
    alphas: list[float] | None = None,
    sweep_dir: str | Path | None = None,
) -> list[dict]:
    """Run ``distill`` once per (T, alpha) and write ``sweep_summary.csv``.

    Each run gets its own results dir ``<sweep_dir>/T{T}_a{alpha}`` and the summary
    lands at ``<sweep_dir>/sweep_summary.csv`` where ``sweep_dir`` defaults to
    ``results/<run_name>``.
    """
    cfg = merge_cfg(DEFAULT_CFG, cfg)
    temperatures = list(temperatures or cfg["sweep"]["temperature"])
    alphas = list(alphas or cfg["sweep"]["alpha"])
    sweep_dir = Path(sweep_dir) if sweep_dir is not None else Path(cfg["results_dir"]) / cfg["run_name"]
    sweep_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for T in temperatures:
        for a in alphas:
            run_cfg = copy.deepcopy(cfg)
            run_cfg["temperature"] = float(T)
            run_cfg["alpha"] = float(a)
            tag = f"T{float(T):g}_a{float(a):g}"
            run_cfg["run_name"] = f"{cfg['run_name']}_{tag}"
            student = student_factory()
            m = distill(run_cfg, teacher, student, train_ds, val_ds, results_dir=sweep_dir / tag)
            rows.append({k: m.get(k) for k in SWEEP_COLUMNS})
            _write_summary(sweep_dir / "sweep_summary.csv", rows)  # rewrite after every run so partial sweeps are usable
    return rows


def _write_summary(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SWEEP_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------------------- CLI


def _build_teacher_from_cfg(cfg: dict, ckpt_path: str | None, device: torch.device) -> nn.Module:
    """Build the teacher and load a checkpoint. Imports workstream 2 lazily."""
    tcfg = cfg["teacher"]
    source = tcfg.get("source", "semdefect.teacher")
    if source == "timm":
        # Smoke / fallback path: any timm classifier (for example resnet18) as a stand-in teacher.
        teacher = build_student(tcfg["name"], num_classes=NUM_CLASSES, pretrained=bool(tcfg.get("pretrained", False)),
                                img_size=int(cfg["img_size"]))
    else:
        from semdefect.teacher import build_teacher  # workstream 2

        teacher = build_teacher(name=tcfg["name"], num_classes=NUM_CLASSES)
    if ckpt_path:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for key in ("model_state_dict", "state_dict", "model", "teacher_state_dict"):
            if isinstance(state, dict) and key in state and isinstance(state[key], dict):
                state = state[key]
                break
        missing, unexpected = teacher.load_state_dict(state, strict=False)
        if missing or unexpected:
            log.warning("teacher checkpoint loaded with missing=%d unexpected=%d keys", len(missing), len(unexpected))
    return teacher.to(device).eval()


def _build_datasets_from_cfg(cfg: dict):
    """Build train/val datasets. Imports workstream 1 lazily."""
    from semdefect.data import CarinthiaDataset, build_transforms  # workstream 1

    size = int(cfg["img_size"])
    # The dataset hands the transform a PIL image (border-cropped, 3-channel), so use the
    # data module's pipeline (Resize, flips, ToTensor, ImageNet Normalize). The earlier
    # tensor-only v2 pipeline here failed on the first batch; found by the 2026-11-03
    # synthetic CPU smoke run. Using the same pipeline as the teacher also keeps the
    # teacher's logits consistent with what it was trained on.
    train_tf = build_transforms(size, train=True, channels=3)
    val_tf = build_transforms(size, train=False, channels=3)
    d = cfg["data"]
    if cfg["cache_teacher_logits"]:
        train_tf = val_tf  # caching requires deterministic inputs
    train_ds = CarinthiaDataset(d["csv_path"], d["root"], split_file=d.get("split_file"), split="train", transform=train_tf)
    val_ds = CarinthiaDataset(d["csv_path"], d["root"], split_file=d.get("split_file"), split="val", transform=val_tf)
    return train_ds, val_ds


def _parse_floats(s: str | None) -> list[float] | None:
    if not s:
        return None
    return [float(v) for v in s.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Knowledge distillation (workstream 3)")
    p.add_argument("--config", required=True, help="YAML config under configs/")
    p.add_argument("--teacher-ckpt", default=None, help="teacher checkpoint path (state dict or dict with a state dict)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (dotted keys ok)")
    p.add_argument("--sweep", action="store_true", help="run the T x alpha sweep from cfg.sweep (or the lists below)")
    p.add_argument("--temperatures", default=None, help="comma list for --sweep, e.g. 2,4,8")
    p.add_argument("--alphas", default=None, help="comma list for --sweep, e.g. 0.5,0.7,0.9")
    p.add_argument("--split-file", default=None, help="split JSON from semdefect.data.splits.make_splits")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    cfg = load_cfg(args.config, args.set)
    if args.split_file:
        cfg["data"]["split_file"] = args.split_file
    seed_everything(int(cfg["seed"]))
    device = pick_device(cfg["device"])
    log.info("config:\n%s", yaml.safe_dump(cfg, sort_keys=False))

    teacher = _build_teacher_from_cfg(cfg, args.teacher_ckpt, device)
    train_ds, val_ds = _build_datasets_from_cfg(cfg)
    scfg = cfg["student"]

    def student_factory() -> nn.Module:
        return build_student(scfg["name"], num_classes=NUM_CLASSES, pretrained=bool(scfg.get("pretrained", True)),
                             img_size=int(cfg["img_size"]))

    if args.sweep:
        rows = run_sweep(cfg, teacher, student_factory, train_ds, val_ds,
                         temperatures=_parse_floats(args.temperatures), alphas=_parse_floats(args.alphas))
        for r in rows:
            log.info("sweep T=%s alpha=%s macro-F1 %.4f drop %.2f", r["temperature"], r["alpha"], r["macro_f1"], r["macro_f1_drop_points"])
    else:
        distill(cfg, teacher, student_factory(), train_ds, val_ds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
