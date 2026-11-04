"""Accuracy of exported graphs: torch modules, ONNX files (onnxruntime) and TensorRT engines.

Every evaluator returns the same dict: `classification_report(...).as_dict()` (accuracy, macro_f1,
macro_f1_4, weighted_f1, per-class precision/recall/F1/support, confusion) plus `n_images` and the
runtime that actually executed (`provider`). Model selection uses VAL; the test split is touched
only by an explicit final-evaluation call.

STATUS of `evaluate_trt_engine`: UNTESTED. There is no CUDA and no TensorRT on the development box.
It reuses `semdefect.bench.backends.TensorRTRunner` and must be validated on the A100 (compare it
against `evaluate_onnx` on the same ONNX/engine pair) before any number from it is reported.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch

from semdefect import CLASS_NAMES, NUM_CLASSES
from semdefect.common.metrics import classification_report


def _report(y_true: list, y_pred: list) -> dict:
    yt = np.concatenate(y_true) if y_true else np.zeros(0, dtype=np.int64)
    yp = np.concatenate(y_pred) if y_pred else np.zeros(0, dtype=np.int64)
    d = classification_report(yt, yp, NUM_CLASSES, CLASS_NAMES).as_dict()
    d["n_images"] = int(yt.size)
    return d


@torch.no_grad()
def evaluate_torch(model: torch.nn.Module, loader: Iterable, device: str | torch.device = "cpu") -> dict:
    model.eval().to(device)
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(np.asarray(y).reshape(-1))
    d = _report(ys, ps)
    d["provider"] = f"torch:{torch.device(device).type}"
    return d


def evaluate_onnx(onnx_path: str | Path, loader: Iterable, providers: Optional[Sequence[str]] = None,
                  device: str = "cpu", intra_op_threads: Optional[int] = None) -> dict:
    """Score an ONNX file with onnxruntime. Fails closed if a requested GPU provider is not active."""
    from semdefect.bench.backends import OnnxRuntimeRunner

    runner = OnnxRuntimeRunner(providers=list(providers) if providers else ["CPUExecutionProvider"],
                               intra_op_threads=intra_op_threads)
    runner.prepare(onnx_path, 1, 0, device)  # batch / img size are not used by the ORT runner
    ys, ps = [], []
    for x, y in loader:
        ps.append(runner.run(x).argmax(1).cpu().numpy())
        ys.append(np.asarray(y).reshape(-1))
    d = _report(ys, ps)
    d["provider"] = runner.provider
    d["provider_notes"] = runner.notes
    runner.teardown()
    return d


def evaluate_trt_engine(engine_path: str | Path, loader: Iterable, batch_size: int, img_size: int,
                        device: str = "cuda") -> dict:
    """UNTESTED HERE (no CUDA / TensorRT on the dev box). Score a serialized TensorRT engine.

    The engine's optimisation profile must accept `batch_size`; the last partial batch is padded
    to `batch_size` with zeros and the padded outputs are discarded.
    """
    from semdefect.bench.backends import TensorRTRunner

    runner = TensorRTRunner(precision="label-only")
    runner.prepare(engine_path, batch_size, img_size, device)
    ys, ps = [], []
    for x, y in loader:
        n = int(x.shape[0])
        if n > batch_size:
            raise ValueError(f"loader batch {n} exceeds engine batch {batch_size}")
        if n < batch_size:
            x = torch.cat([x, x.new_zeros((batch_size - n, *x.shape[1:]))])
        ps.append(runner.run(x)[:n].argmax(1).cpu().numpy())
        ys.append(np.asarray(y).reshape(-1))
    d = _report(ys, ps)
    d["provider"] = runner.provider
    d["status"] = "UNTESTED evaluator: validate against evaluate_onnx on the A100 before reporting"
    runner.teardown()
    return d
