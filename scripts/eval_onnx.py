"""Score an exported ONNX graph (onnxruntime) or a TensorRT engine on a Carinthia split.

VAL is the default; the test split is read only with an explicit `--split test`, which is reserved
for the single final evaluation. Writes <out>/metrics.json (macro_f1_4, macro_f1, accuracy,
per-class precision / recall / F1 / support, confusion, the provider that actually ran, input
hashes) and <out>/provenance.json.

    PYTHONPATH=src python3 scripts/eval_onnx.py --onnx results/export_effb0/student_qdq_ptq.onnx --label ptq_calibrated
    PYTHONPATH=src python3 scripts/eval_onnx.py --onnx results/export_effb0/student_fp32.onnx \
        --providers CUDAExecutionProvider --device cuda          # fails closed if CUDA EP is not active

ONNX Runtime CPU EP runs Q/DQ graphs with CPU INT8 kernels: that is an ACCURACY measurement of the
quantized graph, never evidence of GPU INT8 speed. `--engine` uses
semdefect.quant.evaluate.evaluate_trt_engine, which is UNTESTED on the dev box (no CUDA/TensorRT).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from semdefect.common import paths


def onnx_img_size(path: str | Path) -> Optional[int]:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    dims = m.graph.input[0].type.tensor_type.shape.dim
    if len(dims) == 4 and dims[2].dim_value and dims[2].dim_value == dims[3].dim_value:
        return int(dims[2].dim_value)
    return None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--onnx")
    src.add_argument("--engine", help="TensorRT .engine (UNTESTED evaluator)")
    p.add_argument("--csv", default=paths.REAL_CSV)
    p.add_argument("--root", default=paths.REAL_DATA_ROOT)
    p.add_argument("--split-file", default=paths.SPLIT_FILE)
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="val (default, model selection); test only for the final evaluation")
    p.add_argument("--img-size", type=int, default=None, help="default: the ONNX input's spatial size")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--providers", default="CPUExecutionProvider")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--label", default=None, help="e.g. fp32, ptq_calibrated, qat_trained, fp32_control")
    p.add_argument("--out", default=None, help="output dir (default: <model dir>/eval/<stem>_<split>)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    model_path = Path(a.onnx or a.engine)
    for flag, val in (("--onnx/--engine", model_path), ("--csv", a.csv), ("--split-file", a.split_file)):
        if not Path(val).is_file():
            print(f"[eval] error: {flag} not found: {val}", file=sys.stderr)
            return 2
    if a.split == "test":
        print("[eval] NOTE: scoring the TEST split; reserve this for the final evaluation", file=sys.stderr)

    from torch.utils.data import DataLoader

    from semdefect.common.checkpoint import sha256_file
    from semdefect.common.provenance import write_provenance
    from semdefect.common.seed import seed_everything
    from semdefect.data import CarinthiaDataset, build_transforms
    from semdefect.quant.evaluate import evaluate_onnx, evaluate_trt_engine

    seed_everything(0)
    img = a.img_size or (onnx_img_size(model_path) if a.onnx else None)
    if not img:
        print("[eval] error: --img-size is required (could not infer it from the model)", file=sys.stderr)
        return 2
    ds = CarinthiaDataset(a.csv, a.root, split_file=a.split_file, split=a.split,
                          transform=build_transforms(img, train=False))
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False)
    if a.onnx:
        rep = evaluate_onnx(model_path, dl, providers=a.providers.split(","), device=a.device,
                            intra_op_threads=a.threads)
        runtime = "onnxruntime"
    else:
        rep = evaluate_trt_engine(model_path, dl, a.batch_size, img, device=a.device)
        runtime = "tensorrt (UNTESTED evaluator)"
    out = Path(a.out) if a.out else model_path.parent / "eval" / f"{model_path.stem}_{a.split}"
    rec = {"label": a.label, "model": {"path": str(model_path), "sha256": sha256_file(model_path)},
           "runtime": runtime, "split": a.split, "split_file": str(a.split_file),
           "split_sha256": sha256_file(a.split_file), "img_size": img, **rep}
    if rep.get("provider") == "CPUExecutionProvider":
        rec["device_note"] = "CPU execution provider: accuracy only, not evidence of GPU speed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(rec, indent=2))
    write_provenance(out, split_file=a.split_file, checkpoints=[model_path], extra={"eval": {
        k: rec[k] for k in ("label", "runtime", "split", "img_size", "provider")}})
    per_class = {k: round(v["f1"], 4) for k, v in rep["per_class"].items()}
    print(json.dumps({"label": a.label, "split": a.split, "provider": rep["provider"], "n_images": rep["n_images"],
                      "macro_f1_4": rep["macro_f1_4"], "macro_f1": rep["macro_f1"], "per_class_f1": per_class},
                     indent=2))
    print(f"[eval] wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
