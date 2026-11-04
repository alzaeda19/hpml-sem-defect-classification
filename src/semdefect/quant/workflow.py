"""Labelled quantization workflows: PTQ (calibrated, 0 steps), trained QAT, matched FP32 control.

Labels written into every JSON / checkpoint produced here:

  "fp32"             the distilled student as loaded from its checkpoint, no quantization.
  "ptq_calibrated"   fake-quant inserted (`insert_fake_quant`), activation ranges calibrated on the
                     fixed train-split calibration ids, ZERO training steps. Exported as
                     student_qdq_ptq.onnx. This is post-training quantization, not QAT.
  "qat_trained"      the "ptq_calibrated" model (same calibration ids, same scales) fine-tuned for
                     N steps with a stated loss, selected on val macro_f1_4 among steps
                     {eval_every, 2*eval_every, ..., N}. Saved with key "qat_state_dict";
                     exported as student_qdq_qat.onnx.
  "fp32_control"     the fp32 student fine-tuned with the SAME N steps, loss, optimizer, lr, batch
                     order and selection rule, without fake quant. It separates the effect of
                     quantization from the effect of extra training.

The comparison of interest is qat_trained vs ptq_calibrated; fp32 and fp32_control are context.
QAT is not expected to exceed fp32. Everything here runs on whatever `device` is passed; on the dev
box that is CPU, and CPU fake-quant accuracy says nothing about GPU INT8 speed.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from semdefect import NUM_CLASSES
from semdefect.common.checkpoint import CheckpointError, load_state_strict, read_checkpoint, sha256_file

from .calibration import calibration_dataset, ensure_calibration_ids
from .evaluate import evaluate_torch
from .export import export_onnx
from .qat import calibrate_fake_quant, insert_fake_quant

LABEL_FP32 = "fp32"
LABEL_PTQ = "ptq_calibrated"
LABEL_QAT = "qat_trained"
LABEL_FP32_CONTROL = "fp32_control"

FP32_ONNX = "student_fp32.onnx"
PTQ_ONNX = "student_qdq_ptq.onnx"
QAT_ONNX = "student_qdq_qat.onnx"
QAT_DIR = "qat_trained"
FP32_CONTROL_DIR = "fp32_control"


def _log(msg: str) -> None:
    print(f"[semdefect.quant] {msg}", file=sys.stderr)


# ------------------------------------------------------------------------------------------------
# Loading (fail closed: pretrained=False + strict state dict)
# ------------------------------------------------------------------------------------------------
def load_student(ckpt: str | Path, model_name: Optional[str] = None, img_size: Optional[int] = None,
                 num_classes: int = NUM_CLASSES) -> tuple[torch.nn.Module, dict]:
    """Build the student with pretrained=False and load `ckpt` strictly. Returns (model, info).

    `model_name` / `img_size` default to the checkpoint metadata ("student_name", "img_size") written
    by semdefect.distill.train; a name that disagrees with the metadata is an error.
    """
    from semdefect.distill import build_student

    _, meta, key = read_checkpoint(ckpt)
    if key == "qat_state_dict":
        raise CheckpointError(f"{ckpt} is a QAT checkpoint; use load_qat_student")
    name = model_name or meta.get("student_name")
    if not name:
        raise CheckpointError(f"{ckpt} has no 'student_name' metadata; pass model_name explicitly")
    if model_name and meta.get("student_name") and meta["student_name"] != model_name:
        raise CheckpointError(f"model_name {model_name!r} != checkpoint student_name {meta['student_name']!r}")
    size = int(img_size or meta.get("img_size") or 224)
    model = build_student(name, num_classes=num_classes, pretrained=False, img_size=size)
    info = load_state_strict(model, ckpt)
    info.update({"student_name": name, "img_size": size})
    return model.eval(), info


def load_qat_student(ckpt: str | Path, num_classes: int = NUM_CLASSES) -> tuple[torch.nn.Module, dict]:
    """Rebuild a trained fake-quant student from a "qat_state_dict" checkpoint (strict)."""
    from semdefect.distill import build_student

    _, meta, key = read_checkpoint(ckpt)
    if key != "qat_state_dict":
        raise CheckpointError(f"{ckpt} has key {key!r}, expected 'qat_state_dict'")
    if meta.get("label") != LABEL_QAT:
        raise CheckpointError(f"{ckpt} label is {meta.get('label')!r}, expected {LABEL_QAT!r}")
    name, size = meta["student_name"], int(meta["img_size"])
    fq = insert_fake_quant(build_student(name, num_classes=num_classes, pretrained=False, img_size=size),
                           per_channel_weights=bool(meta.get("per_channel_weights", True)))
    info = load_state_strict(fq, ckpt)
    info.update({"student_name": name, "img_size": size})
    return fq.eval(), info


# ------------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------------
@dataclass
class DataSpec:
    csv: str
    root: str
    split_file: str
    img_size: int
    num_workers: int = 0


def eval_loader(spec: DataSpec, split: str = "val", batch_size: int = 64) -> DataLoader:
    from semdefect.data import CarinthiaDataset, build_transforms

    if split not in ("val", "test"):
        raise ValueError("eval split must be 'val' or 'test'")
    ds = CarinthiaDataset(spec.csv, spec.root, split_file=spec.split_file, split=split,
                          transform=build_transforms(spec.img_size, train=False))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=spec.num_workers)


def train_loader(spec: DataSpec, batch_size: int, seed: int) -> DataLoader:
    """Seeded shuffle, so QAT and the FP32 control see the identical batch order."""
    from semdefect.data import CarinthiaDataset, build_transforms

    ds = CarinthiaDataset(spec.csv, spec.root, split_file=spec.split_file, split="train",
                          transform=build_transforms(spec.img_size, train=True))
    g = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g, num_workers=spec.num_workers,
                      drop_last=len(ds) > batch_size)


def calib_loader(spec: DataSpec, export_dir: str | Path, n_calib: int, seed: int,
                 batch_size: int = 32) -> tuple[DataLoader, Path, dict]:
    path, rec = ensure_calibration_ids(spec.csv, spec.root, spec.split_file, export_dir, n_calib, seed)
    ds = calibration_dataset(spec.csv, spec.root, spec.split_file, rec["file_names"], spec.img_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=spec.num_workers), path, rec


# ------------------------------------------------------------------------------------------------
# PTQ: fake-quant calibration, zero training steps
# ------------------------------------------------------------------------------------------------
def ptq_calibrate(model: torch.nn.Module, loader: DataLoader, device: str = "cpu") -> tuple[torch.nn.Module, dict]:
    fq = insert_fake_quant(copy.deepcopy(model).cpu()).to(device)
    stats = calibrate_fake_quant(fq, _on_device(loader, device), max_batches=None)
    stats.update({"label": LABEL_PTQ, "training_steps": 0})
    return fq.eval(), stats


def _on_device(loader, device):
    for x, y in loader:
        yield x.to(device), y


# ------------------------------------------------------------------------------------------------
# Shared fine-tuning loop (trained QAT and matched FP32 control)
# ------------------------------------------------------------------------------------------------
@dataclass
class FinetuneConfig:
    steps: int = 500
    lr: float = 1e-4
    weight_decay: float = 0.0
    batch_size: int = 32
    eval_every: int = 50
    loss: str = "ce"            # "ce" or "ce+kd"
    kd_T: float = 4.0
    kd_alpha: float = 0.5       # weight on the KD term; (1 - alpha) on CE
    seed: int = 42
    device: str = "cpu"

    def loss_description(self) -> str:
        if self.loss == "ce":
            return "cross_entropy(student_logits, labels), unweighted"
        if self.loss == "ce+kd":
            return (f"(1-{self.kd_alpha})*CE + {self.kd_alpha}*T^2*KL(softmax(teacher/T) || softmax(student/T)), "
                    f"T={self.kd_T}")
        raise ValueError("loss must be 'ce' or 'ce+kd'")


def _loss(cfg: FinetuneConfig, logits, y, teacher_logits=None):
    ce = F.cross_entropy(logits, y)
    if cfg.loss == "ce":
        return ce
    if teacher_logits is None:
        raise ValueError("loss 'ce+kd' needs a teacher")
    T = cfg.kd_T
    kd = F.kl_div(F.log_softmax(logits / T, dim=1), F.softmax(teacher_logits / T, dim=1),
                  reduction="batchmean") * T * T
    return (1 - cfg.kd_alpha) * ce + cfg.kd_alpha * kd


def finetune(model: torch.nn.Module, train_dl: DataLoader, val_dl: DataLoader, cfg: FinetuneConfig,
             teacher: Optional[torch.nn.Module] = None) -> dict:
    """Train `model` for exactly cfg.steps optimizer steps; select the best val macro_f1_4 checkpoint.

    Candidates are the evaluations at multiples of eval_every and at the final step (step 0 is
    evaluated and recorded but is not a candidate, so the selected model is always trained).
    Ties keep the earlier step. Returns {"best_state", "best_step", "best_val", "history", ...}.
    """
    cfg.loss_description()  # validates cfg.loss
    if cfg.steps < 1 or cfg.eval_every < 1:
        raise ValueError("steps and eval_every must be >= 1")
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    model = model.to(dev)
    if teacher is not None:
        teacher = teacher.to(dev).eval()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    history = [{"step": 0, "val": _val_summary(evaluate_torch(model, val_dl, dev))}]
    best = {"score": float("-inf"), "step": None, "state": None, "val": None}
    step, t0 = 0, time.perf_counter()
    eval_steps = set(range(cfg.eval_every, cfg.steps + 1, cfg.eval_every)) | {cfg.steps}
    while step < cfg.steps:
        for x, y in train_dl:
            model.train()
            x, y = x.to(dev), y.to(dev)
            t_logits = None
            if teacher is not None and cfg.loss == "ce+kd":
                with torch.no_grad():
                    t_logits = teacher(x)
            loss = _loss(cfg, model(x), y, t_logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step in eval_steps:
                rep = evaluate_torch(model, val_dl, dev)
                score = float(rep["macro_f1_4"])
                history.append({"step": step, "train_loss": float(loss.detach()), "val": _val_summary(rep)})
                if score > best["score"]:
                    best = {"score": score, "step": step, "val": rep,
                            "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            if step >= cfg.steps:
                break
    model.load_state_dict(best["state"])
    return {"best_state": best["state"], "best_step": best["step"], "best_val": best["val"],
            "history": history, "train_time_s": round(time.perf_counter() - t0, 2), "steps": step,
            "model": model.eval()}


def _val_summary(rep: dict) -> dict:
    return {k: rep[k] for k in ("macro_f1_4", "macro_f1", "accuracy", "n_images")}


# ------------------------------------------------------------------------------------------------
# High-level steps used by `python -m semdefect.quant.cli` and scripts/quant_smoke.py
# ------------------------------------------------------------------------------------------------
def _write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def _provenance(export_dir: Path, step_name: str, spec: Optional[DataSpec], checkpoints, extra: dict) -> None:
    from semdefect.common.provenance import write_provenance

    write_provenance(Path(export_dir) / "provenance" / step_name,
                     split_file=spec.split_file if spec else None, checkpoints=checkpoints, extra=extra)


def _file_rec(p: Path) -> dict:
    return {"path": str(p), "sha256": sha256_file(p)}


def run_export_fp32(student_ckpt, export_dir, img_size: Optional[int] = None, opset: int = 17) -> dict:
    export_dir = Path(export_dir)
    model, info = load_student(student_ckpt, img_size=img_size)
    res = export_onnx(model, info["img_size"], export_dir / FP32_ONNX, opset=opset, dynamic_batch=True)
    if not (res.checker_ok and res.ort_ok):
        raise RuntimeError(f"fp32 export failed checks: {res.errors}")
    out = {"label": LABEL_FP32, "student": info, "export": res.as_dict(), "onnx": _file_rec(export_dir / FP32_ONNX)}
    _write_json(export_dir / "export_fp32.json", out)
    _provenance(export_dir, "export_fp32", None, [student_ckpt], {"quant_step": out})
    return out


def run_ptq_export(student_ckpt, spec: DataSpec, export_dir, n_calib: int = 512, seed: int = 42,
                   calib_batch_size: int = 32, device: str = "cpu", opset: int = 17) -> dict:
    export_dir = Path(export_dir)
    model, info = load_student(student_ckpt, img_size=spec.img_size)
    dl, ids_path, rec = calib_loader(spec, export_dir, n_calib, seed, calib_batch_size)
    fq, stats = ptq_calibrate(model, dl, device)
    fq = fq.cpu().eval()
    res = export_onnx(fq, spec.img_size, export_dir / PTQ_ONNX, opset=opset, dynamic_batch=True)
    if not (res.checker_ok and res.has_qdq and res.ort_ok):
        raise RuntimeError(f"PTQ Q/DQ export failed checks: {res.errors}")
    out = {"label": LABEL_PTQ, "training_steps": 0, "student": info, "calibration": stats,
           "calibration_ids": _file_rec(ids_path), "n_calib_selected": rec["n_selected"],
           "export": res.as_dict(), "onnx": _file_rec(export_dir / PTQ_ONNX),
           "note": "post-training quantization (calibrated fake quant, 0 training steps); not QAT"}
    _write_json(export_dir / "ptq_export.json", out)
    _provenance(export_dir, "ptq_export", spec, [student_ckpt],
                {"quant_step": out, "calibration_ids_sha256": out["calibration_ids"]["sha256"]})
    return out


def _load_teacher(teacher_ckpt, teacher_name: str, img_size: int):
    from semdefect.teacher import build_teacher

    t = build_teacher(name=teacher_name, num_classes=NUM_CLASSES, pretrained=False, img_size=img_size)
    load_state_strict(t, teacher_ckpt)
    return t.eval()


def run_finetune(kind: str, student_ckpt, spec: DataSpec, export_dir, cfg: FinetuneConfig,
                 n_calib: int = 512, calib_batch_size: int = 32, teacher_ckpt=None,
                 teacher_name: str = "dinov2_vitb14") -> dict:
    """kind = "qat" (trained QAT from the PTQ starting point) or "fp32_control" (same recipe, no quant)."""
    if kind not in ("qat", "fp32_control"):
        raise ValueError("kind must be 'qat' or 'fp32_control'")
    export_dir = Path(export_dir)
    model, info = load_student(student_ckpt, img_size=spec.img_size)
    # Both kinds resolve the same calibration_ids.json (provenance); only QAT uses it, to start from
    # exactly the PTQ model (same ids, same order, same activation scales).
    dl, ids_path, rec = calib_loader(spec, export_dir, n_calib, cfg.seed, calib_batch_size)
    start: dict = {}
    if kind == "qat":
        model, start = ptq_calibrate(model, dl, cfg.device)
    teacher = None
    if cfg.loss == "ce+kd":
        if not teacher_ckpt:
            raise ValueError("--loss ce+kd needs --teacher-ckpt")
        teacher = _load_teacher(teacher_ckpt, teacher_name, spec.img_size)
    res = finetune(model, train_loader(spec, cfg.batch_size, cfg.seed), eval_loader(spec, "val"), cfg, teacher)
    label = LABEL_QAT if kind == "qat" else LABEL_FP32_CONTROL
    run_dir = export_dir / (QAT_DIR if kind == "qat" else FP32_CONTROL_DIR)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"label": label, "student_name": info["student_name"], "img_size": spec.img_size,
            "num_classes": NUM_CLASSES, "steps": res["steps"], "best_step": res["best_step"],
            "loss": cfg.loss, "loss_description": cfg.loss_description(), "lr": cfg.lr,
            "batch_size": cfg.batch_size, "eval_every": cfg.eval_every, "seed": cfg.seed,
            "selection": "max val macro_f1_4 over eval steps (step 0 excluded, ties keep earlier)",
            "val_macro_f1_4": float(res["best_val"]["macro_f1_4"]),
            "source_ckpt": str(student_ckpt), "source_ckpt_sha256": info["sha256"],
            "calibration_ids_sha256": sha256_file(ids_path), "per_channel_weights": True}
    key = "qat_state_dict" if kind == "qat" else "student_state_dict"
    ckpt_path = run_dir / "best.pt"
    torch.save({key: res["best_state"], **meta}, ckpt_path)
    out = {**meta, "checkpoint": _file_rec(ckpt_path), "ptq_start": start, "history": res["history"],
           "best_val": res["best_val"], "train_time_s": res["train_time_s"], "device": cfg.device,
           "eval_split": "val"}
    _write_json(run_dir / "metrics.json", out)
    from semdefect.common.provenance import write_provenance

    write_provenance(run_dir, split_file=spec.split_file, checkpoints=[student_ckpt, ckpt_path, teacher_ckpt],
                     extra={"quant_step": {k: v for k, v in out.items() if k != "history"},
                            "calibration_ids_sha256": meta["calibration_ids_sha256"]})
    return out


def run_qat_export(qat_ckpt, export_dir, opset: int = 17) -> dict:
    export_dir = Path(export_dir)
    fq, info = load_qat_student(qat_ckpt)
    _, meta, _ = read_checkpoint(qat_ckpt)
    res = export_onnx(fq.cpu().eval(), info["img_size"], export_dir / QAT_ONNX, opset=opset, dynamic_batch=True)
    if not (res.checker_ok and res.has_qdq and res.ort_ok):
        raise RuntimeError(f"QAT Q/DQ export failed checks: {res.errors}")
    out = {"label": LABEL_QAT, "qat_meta": meta, "export": res.as_dict(), "onnx": _file_rec(export_dir / QAT_ONNX)}
    _write_json(export_dir / "qat_export.json", out)
    _provenance(export_dir, "qat_export", None, [qat_ckpt], {"quant_step": out})
    return out


def asdict_cfg(cfg: FinetuneConfig) -> dict:
    return asdict(cfg)
