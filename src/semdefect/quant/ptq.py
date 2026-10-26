"""Post-training static quantization on CPU (torch.ao FX graph mode).

`ptq_cpu` produces an INT8 model that runs with fbgemm / x86 / qnnpack kernels on CPU.
It exists to answer one question: how much accuracy does INT8 cost without training,
per class, compared to QAT? It is NOT a GPU INT8 path and its latency must never be
quoted as GPU evidence. The GPU counterpart is a TensorRT calibration cache built with
trtexec on Greene (see `semdefect.quant.export.build_trt_command` and
docs/EXPORT_FEASIBILITY.md).
"""
from __future__ import annotations

import copy
import time
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

from semdefect.common.metrics import ClassificationReport, classification_report, macro_f1_drop

from .qat import set_backend


def _unpack(batch):
    if isinstance(batch, (tuple, list)):
        return batch[0], (batch[1] if len(batch) > 1 else None)
    return batch, None


def _count_quantized_modules(model: nn.Module) -> int:
    n = 0
    for m in model.modules():
        mod = type(m).__module__
        if mod.startswith("torch.ao.nn.quantized") or mod.startswith("torch.ao.nn.intrinsic.quantized"):
            n += 1
    return n


@torch.no_grad()
def ptq_cpu(
    model: nn.Module,
    calib_loader: Iterable,
    backend: str = "fbgemm",
    max_batches: int | None = None,
    example_input: torch.Tensor | None = None,
    observer: str = "histogram",
) -> tuple[nn.Module, dict]:
    """FX post-training static quantization. Returns (int8_model, stats).

    `calib_loader` yields tensors or (tensor, label) batches on CPU. `stats` records the
    backend, number of calibration batches and images, timings, and the number of
    quantized modules in the result. The result is CPU-only.

    `observer="histogram"` is torch's default activation observer for fbgemm / x86
    (best accuracy, slow: about 1 s per batch for resnet18 on a 2-thread CPU);
    `observer="minmax"` swaps in MinMaxObserver, which is what tests use.
    """
    set_backend(backend)
    from torch.ao.quantization import (
        MinMaxObserver,
        QConfig,
        QConfigMapping,
        default_per_channel_weight_observer,
        get_default_qconfig_mapping,
    )
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    if observer == "histogram":
        qmap = get_default_qconfig_mapping(backend)
    elif observer == "minmax":
        reduce_range = backend in ("fbgemm", "x86")
        qconfig = QConfig(
            activation=MinMaxObserver.with_args(reduce_range=reduce_range),
            weight=default_per_channel_weight_observer,
        )
        qmap = QConfigMapping().set_global(qconfig)
    else:
        raise ValueError("observer must be 'histogram' or 'minmax'")

    model = copy.deepcopy(model).cpu().eval()
    calib_iter = iter(calib_loader)
    first = None
    if example_input is None:
        first = next(calib_iter)
        example_input, _ = _unpack(first)
    example_input = example_input.detach().cpu()

    t0 = time.perf_counter()
    prepared = prepare_fx(model, qmap, (example_input,))
    t_prepare = time.perf_counter() - t0

    n_batches = n_images = 0
    t0 = time.perf_counter()

    def _run(b):
        nonlocal n_batches, n_images
        x, _ = _unpack(b)
        prepared(x.cpu())
        n_batches += 1
        n_images += int(x.shape[0])

    if first is not None:
        _run(first)
    for batch in calib_iter:
        if max_batches is not None and n_batches >= max_batches:
            break
        _run(batch)
    t_calib = time.perf_counter() - t0

    t0 = time.perf_counter()
    quantized = convert_fx(prepared)
    t_convert = time.perf_counter() - t0

    stats = {
        "path": "pytorch_cpu_ptq_fx",
        "backend": backend,
        "observer": observer,
        "n_calib_batches": n_batches,
        "n_calib_images": n_images,
        "prepare_time_s": t_prepare,
        "calibrate_time_s": t_calib,
        "convert_time_s": t_convert,
        "n_quantized_modules": _count_quantized_modules(quantized),
        "note": "CPU INT8 (torch.ao). Accuracy comparison only; not evidence of GPU INT8 speed.",
    }
    return quantized, stats


@torch.no_grad()
def _predict(model: nn.Module, loader: Iterable, max_batches: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = _unpack(batch)
        if y is None:
            raise ValueError("comparison loader must yield (images, labels)")
        logits = model(x.cpu())
        ps.append(logits.argmax(dim=1).cpu().numpy())
        ys.append(np.asarray(y).reshape(-1))
    return np.concatenate(ys), np.concatenate(ps)


def compare_fp32_int8(
    fp32_model: nn.Module,
    int8_model: nn.Module,
    loader: Iterable,
    num_classes: int = 6,
    class_names: list[str] | None = None,
    max_batches: int | None = None,
) -> dict:
    """Per-class accuracy comparison of a float model and its quantized counterpart.

    `loader` is iterated twice (once per model), so pass a re-iterable loader. Returns
    `{"fp32": ClassificationReport, "int8": ClassificationReport,
    "macro_f1_drop_points": float, "per_class_f1_delta": {name: int8_f1 - fp32_f1}}`
    plus the two reports as dicts under "fp32_dict" / "int8_dict" for JSON dumps.
    """
    y_true, y_fp32 = _predict(fp32_model, loader, max_batches)
    y_true2, y_int8 = _predict(int8_model, loader, max_batches)
    if y_true.shape != y_true2.shape or not np.array_equal(y_true, y_true2):
        raise ValueError("loader yielded different labels on the second pass; pass a deterministic loader")
    rep_fp32: ClassificationReport = classification_report(y_true, y_fp32, num_classes, class_names)
    rep_int8: ClassificationReport = classification_report(y_true, y_int8, num_classes, class_names)
    names = class_names or [str(i) for i in range(num_classes)]
    delta = {n: float(rep_int8.per_class_f1[i] - rep_fp32.per_class_f1[i]) for i, n in enumerate(names)}
    return {
        "fp32": rep_fp32,
        "int8": rep_int8,
        "fp32_dict": rep_fp32.as_dict(),
        "int8_dict": rep_int8.as_dict(),
        "macro_f1_drop_points": macro_f1_drop(rep_fp32.macro_f1, rep_int8.macro_f1),
        "per_class_f1_delta": delta,
        "n_eval_images": int(y_true.size),
    }
