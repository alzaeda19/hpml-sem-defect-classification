"""Parity of eager fp32 vs ONNX Runtime and torch.compile on REAL dataset images (primary).

Uses exactly the harness functions (`load_model`, `load_parity_images`, `parity_report`), so the
numbers match `python -m semdefect.bench.harness --parity-against-eager`. Real images from the VAL
split (default) are the primary parity input; N(0,1) noise is reported only as a labelled
secondary diagnostic (for a BatchNorm network it is far outside the training distribution and
inflates logits). Reported per candidate: max abs diff, relative diff (max abs diff / max |eager
logit|), mean abs diff, top-1 agreement.

    PYTHONPATH=src python3 scripts/parity_check.py --ckpt results/distill_effb0/best.pt \
        --onnx results/export_effb0/student_fp32.onnx --img-size 224 [--out parity_check.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from semdefect.bench.backends import OnnxRuntimeRunner, TorchCompileRunner, TorchEagerRunner
from semdefect.bench.harness import load_model, load_parity_images, parity_report
from semdefect.common import paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model-name", default=None, help="default: checkpoint student_name")
    p.add_argument("--model-kind", choices=["auto", "teacher", "student"], default="student")
    p.add_argument("--onnx", default=None)
    p.add_argument("--csv", default=paths.REAL_CSV)
    p.add_argument("--root", default=paths.REAL_DATA_ROOT)
    p.add_argument("--split-file", default=paths.SPLIT_FILE)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--atol", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-noise", action="store_true", help="skip the secondary noise diagnostic")
    p.add_argument("--out", default=None, help="also write the JSON here")
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    from semdefect.common.checkpoint import checkpoint_meta

    name = a.model_name or (checkpoint_meta(a.ckpt) or {}).get("student_name") or "efficientnet_b0"
    model = load_model(name, a.ckpt, kind=a.model_kind, img_size=a.img_size)
    real_x, real_info = load_parity_images(a.csv, a.root, a.split_file, a.split, a.n, a.img_size, a.seed)
    noise_x = None if a.no_noise else torch.randn(real_x.shape, generator=torch.Generator().manual_seed(a.seed + 1))
    ref = TorchEagerRunner()
    ref.prepare(model, a.batch_size, a.img_size, "cpu")
    out = {"device": "cpu", "reference": "eager fp32", "split": a.split, "n_images": int(real_x.shape[0]),
           "checkpoint": model.semdefect_ckpt_info.get("path"), "checkpoint_sha256": model.semdefect_ckpt_info.get("sha256")}
    if a.onnx:
        cand = OnnxRuntimeRunner(providers=["CPUExecutionProvider"])
        cand.prepare(a.onnx, a.batch_size, a.img_size, "cpu")
        out["ort_cpu"] = parity_report(ref, cand, real_x, real_info, noise_x, a.atol, 1.0, a.batch_size)
        cand.teardown()
    if not a.no_compile:
        cand = TorchCompileRunner()
        cand.prepare(model, a.batch_size, a.img_size, "cpu")
        out["torch_compile"] = parity_report(ref, cand, real_x, real_info, noise_x, a.atol, 1.0, a.batch_size)
        out["torch_compile"]["compile_ok"] = cand.compile_ok
        cand.teardown()
    for v in out.values():
        if isinstance(v, dict):
            v.pop("primary_file_names", None)
    text = json.dumps(out, indent=2)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
