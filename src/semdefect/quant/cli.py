"""Quantization / export CLI. Every subcommand writes labelled JSON and provenance under --export-dir.

    python -m semdefect.quant.cli calib-ids     # <export_dir>/calibration_ids.json (train split only)
    python -m semdefect.quant.cli export-fp32   # student_fp32.onnx                     label "fp32"
    python -m semdefect.quant.cli ptq-export    # student_qdq_ptq.onnx, 0 train steps   label "ptq_calibrated"
    python -m semdefect.quant.cli qat-train --steps N   # qat_trained/best.pt ("qat_state_dict") label "qat_trained"
    python -m semdefect.quant.cli fp32-control --steps N # fp32_control/best.pt, same N / loss   label "fp32_control"
    python -m semdefect.quant.cli qat-export    # student_qdq_qat.onnx from qat_trained/best.pt
    python -m semdefect.quant.cli trt-commands  # print the canonical trtexec commands (.engine, b64 + b1)

Defaults are the canonical paths in semdefect.common.paths (real data, splits/carinthia_seed42.json,
results/distill_effb0/best.pt, results/export_effb0). Model selection uses VAL only; nothing here
reads the test split. Accuracy of the exported graphs: scripts/eval_onnx.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from semdefect.common import paths


def _common(p: argparse.ArgumentParser, data: bool = True) -> None:
    p.add_argument("--student-ckpt", default=paths.STUDENT_CKPT)
    p.add_argument("--export-dir", default=paths.EXPORT_DIR)
    p.add_argument("--img-size", type=int, default=None, help="default: checkpoint metadata img_size, else 224")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--opset", type=int, default=17)
    if data:
        p.add_argument("--csv", default=paths.REAL_CSV)
        p.add_argument("--root", default=paths.REAL_DATA_ROOT)
        p.add_argument("--split-file", default=paths.SPLIT_FILE)
        p.add_argument("--n-calib", type=int, default=512, help="calibration images from the train split")
        p.add_argument("--calib-batch-size", type=int, default=32)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--device", default="cpu")


def _finetune_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--steps", type=int, required=True, help="optimizer steps (same N for qat-train and fp32-control)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--loss", choices=["ce", "ce+kd"], default="ce")
    p.add_argument("--teacher-ckpt", default=None, help="required for --loss ce+kd")
    p.add_argument("--teacher-name", default="dinov2_vitb14")
    p.add_argument("--kd-T", type=float, default=4.0)
    p.add_argument("--kd-alpha", type=float, default=0.5)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m semdefect.quant.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    _common(sub.add_parser("calib-ids", help="write calibration_ids.json"))
    _common(sub.add_parser("export-fp32", help="export student_fp32.onnx"), data=False)
    _common(sub.add_parser("ptq-export", help="calibrate fake quant (0 steps) and export student_qdq_ptq.onnx"))
    q = sub.add_parser("qat-train", help="fine-tune the calibrated fake-quant model for N steps")
    _common(q)
    _finetune_args(q)
    c = sub.add_parser("fp32-control", help="fine-tune the fp32 student with the same recipe as qat-train")
    _common(c)
    _finetune_args(c)
    e = sub.add_parser("qat-export", help="export student_qdq_qat.onnx from the trained QAT checkpoint")
    _common(e, data=False)
    e.add_argument("--qat-ckpt", default=None, help="default: <export-dir>/qat_trained/best.pt")
    t = sub.add_parser("trt-commands", help="print the canonical trtexec commands")
    t.add_argument("--export-dir", default=paths.EXPORT_DIR)
    t.add_argument("--img-size", type=int, default=224)
    return p


def _img_size(args) -> int:
    if args.img_size:
        return int(args.img_size)
    from semdefect.common.checkpoint import checkpoint_meta

    meta = checkpoint_meta(args.student_ckpt) or {}
    return int(meta.get("img_size") or 224)


def _check_inputs(args) -> None:
    missing = [f"{flag} {val}" for flag, val in (("--student-ckpt", getattr(args, "student_ckpt", None)),
                                                 ("--csv", getattr(args, "csv", None)),
                                                 ("--split-file", getattr(args, "split_file", None)))
               if val is not None and not Path(val).is_file()]
    if missing:
        raise SystemExit("error: required input not found: " + ", ".join(missing))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "trt-commands":
        from .export import canonical_engines

        for e in canonical_engines(args.export_dir, args.img_size):
            print(e["command"])
        return 0

    from semdefect.common.seed import seed_everything

    seed_everything(args.seed)
    if args.cmd == "qat-export":
        from .workflow import QAT_DIR, run_qat_export

        ck = args.qat_ckpt or str(Path(args.export_dir) / QAT_DIR / "best.pt")
        if not Path(ck).is_file():
            raise SystemExit(f"error: QAT checkpoint not found: {ck} (run qat-train first)")
        out = run_qat_export(ck, args.export_dir, opset=args.opset)
        print(json.dumps({"label": out["label"], "onnx": out["onnx"]}, indent=2))
        return 0
    _check_inputs(args)
    from . import workflow as wf

    if args.cmd == "export-fp32":
        out = wf.run_export_fp32(args.student_ckpt, args.export_dir, img_size=args.img_size, opset=args.opset)
        print(json.dumps({"label": out["label"], "onnx": out["onnx"]}, indent=2))
        return 0
    spec = wf.DataSpec(args.csv, args.root, args.split_file, _img_size(args), args.num_workers)
    if args.cmd == "calib-ids":
        from .calibration import CALIB_IDS_FILE, write_calibration_ids

        rec = write_calibration_ids(spec.csv, spec.root, spec.split_file, Path(args.export_dir) / CALIB_IDS_FILE,
                                    args.n_calib, args.seed)
        print(json.dumps({k: v for k, v in rec.items() if k != "file_names"}, indent=2))
        return 0
    if args.cmd == "ptq-export":
        out = wf.run_ptq_export(args.student_ckpt, spec, args.export_dir, args.n_calib, args.seed,
                                args.calib_batch_size, args.device, args.opset)
        print(json.dumps({"label": out["label"], "training_steps": 0, "onnx": out["onnx"]}, indent=2))
        return 0
    cfg = wf.FinetuneConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                            eval_every=args.eval_every, loss=args.loss, kd_T=args.kd_T, kd_alpha=args.kd_alpha,
                            seed=args.seed, device=args.device)
    kind = "qat" if args.cmd == "qat-train" else "fp32_control"
    out = wf.run_finetune(kind, args.student_ckpt, spec, args.export_dir, cfg, args.n_calib, args.calib_batch_size,
                          args.teacher_ckpt, args.teacher_name)
    print(json.dumps({k: out[k] for k in ("label", "steps", "best_step", "loss", "val_macro_f1_4", "checkpoint")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
