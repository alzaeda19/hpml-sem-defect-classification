"""ONNX export, ONNX Runtime smoke tests, and trtexec command construction.

Nothing here touches TensorRT. `build_trt_command` only returns the string to run on
Greene (A100 + TensorRT). `onnxruntime_providers` tells the bench workstream which
execution providers exist at runtime so a CPU EP run is never reported as GPU.
"""
from __future__ import annotations

import os
import shlex
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

QDQ_OPS = ("QuantizeLinear", "DequantizeLinear")
MIN_QDQ_OPSET = 13  # per-channel / int8 Q/DQ with axis attribute requires opset >= 13


def _log(msg: str) -> None:
    print(f"[semdefect.quant.export] {msg}", file=sys.stderr)


@dataclass
class ExportResult:
    onnx_path: str
    exporter: str  # "legacy" (dynamo=False) or "dynamo" (dynamo=True)
    opset: int
    dynamic_batch: bool
    checker_ok: bool
    n_quantize_linear: int
    n_dequantize_linear: int
    n_nodes: int
    ort_ok: bool
    ort_max_abs_diff: float | None
    ort_providers: list[str] = field(default_factory=list)
    export_time_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def has_qdq(self) -> bool:
        return self.n_quantize_linear > 0 and self.n_dequantize_linear > 0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["has_qdq"] = self.has_qdq
        return d


def onnxruntime_providers() -> list[str]:
    """Execution providers available in the installed onnxruntime (empty if not installed).

    'CUDAExecutionProvider' / 'TensorrtExecutionProvider' only appear with onnxruntime-gpu
    on a CUDA box. On this box the list is CPU (and Azure) only.
    """
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return []


def count_qdq_nodes(model_or_path) -> tuple[int, int]:
    """Return (n_QuantizeLinear, n_DequantizeLinear) in an ONNX model or file."""
    import onnx

    model = onnx.load(str(model_or_path)) if isinstance(model_or_path, (str, os.PathLike)) else model_or_path
    ops = [n.op_type for n in model.graph.node]
    return ops.count("QuantizeLinear"), ops.count("DequantizeLinear")


def scalarize_qdq_params(model) -> int:
    """Reshape 1-element Q/DQ scale and zero_point initializers from [1] to [] (scalar).

    The legacy exporter emits torch.ao fake-quant scale buffers with shape [1]. ONNX
    Runtime's Q/DQ fusion (QLinearAdd, QLinearMul) and TensorRT both require a scalar
    for per-tensor quantization. Returns the number of initializers changed.
    """
    inits = {i.name: i for i in model.graph.initializer}
    changed = 0
    for node in model.graph.node:
        if node.op_type not in QDQ_OPS:
            continue
        for name in node.input[1:3]:
            init = inits.get(name)
            if init is not None and list(init.dims) == [1]:
                del init.dims[:]
                changed += 1
    return changed


def _torch_export(model, example, out_path, opset, dynamic_batch, dynamo: bool) -> None:
    kwargs = dict(
        opset_version=opset,
        input_names=["input"],
        output_names=["logits"],
        dynamo=dynamo,
    )
    if dynamo:
        kwargs["dynamic_shapes"] = {"x": {0: "batch"}} if dynamic_batch else None
        kwargs["external_data"] = False
    else:
        kwargs["dynamic_axes"] = {"input": {0: "batch"}, "logits": {0: "batch"}} if dynamic_batch else None
        kwargs["do_constant_folding"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (example,), str(out_path), **kwargs)


def export_onnx(
    model: nn.Module,
    img_size: int,
    out_path: str | os.PathLike,
    opset: int = 17,
    dynamic_batch: bool = True,
    example_batch: int = 2,
    atol: float = 1e-3,
    check_ort: bool = True,
    prefer_dynamo: bool = False,
) -> ExportResult:
    """Export `model` ([B,3,H,W] -> [B,6]) to ONNX and smoke-test it.

    Tries the legacy TorchScript exporter (dynamo=False) first, then the dynamo
    exporter if that fails (or the other way round with `prefer_dynamo=True`). Runs
    `onnx.checker`, counts QuantizeLinear / DequantizeLinear nodes, and compares an
    onnxruntime CPU run against torch on the same input. All of that is recorded in
    the returned `ExportResult`; nothing is silently swallowed except that a failed
    ORT check sets `ort_ok=False` and appends to `errors`.
    """
    import onnx

    if opset < MIN_QDQ_OPSET:
        warnings.warn(f"opset {opset} < {MIN_QDQ_OPSET}: Q/DQ nodes with axis / int8 need opset >= 13", stacklevel=2)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval()
    example = torch.randn(example_batch, 3, img_size, img_size)
    with torch.no_grad():
        ref = model(example).detach().cpu().numpy()

    errors: list[str] = []
    order = [True, False] if prefer_dynamo else [False, True]
    exporter = None
    t0 = time.perf_counter()
    for dynamo in order:
        try:
            _torch_export(model, example, out_path, opset, dynamic_batch, dynamo)
            exporter = "dynamo" if dynamo else "legacy"
            break
        except Exception as exc:  # noqa: BLE001
            msg = f"{'dynamo' if dynamo else 'legacy'} exporter failed: {type(exc).__name__}: {str(exc)[:200]}"
            errors.append(msg)
            _log(msg)
    export_time = time.perf_counter() - t0
    if exporter is None:
        raise RuntimeError("both ONNX exporters failed: " + " | ".join(errors))
    _log(f"export_onnx: {exporter} exporter, opset {opset}, dynamic_batch={dynamic_batch} -> {out_path}")

    onnx_model = onnx.load(str(out_path))
    n_fixed = scalarize_qdq_params(onnx_model)
    if n_fixed:
        onnx.save(onnx_model, str(out_path))
        _log(f"export_onnx: scalarized {n_fixed} Q/DQ scale/zero_point initializers")
    try:
        onnx.checker.check_model(onnx_model)
        checker_ok = True
    except Exception as exc:  # noqa: BLE001
        checker_ok = False
        errors.append(f"onnx.checker failed: {type(exc).__name__}: {str(exc)[:200]}")
    n_q, n_dq = count_qdq_nodes(onnx_model)

    ort_ok, max_diff, providers = False, None, onnxruntime_providers()
    if check_ort:
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            out = sess.run(None, {"input": example.numpy()})[0]
            max_diff = float(np.abs(out - ref).max())
            ort_ok = bool(out.shape == ref.shape and max_diff <= atol)
            if not ort_ok:
                errors.append(f"onnxruntime output differs from torch: max abs diff {max_diff:.3e} > atol {atol}")
            if dynamic_batch:
                for b in (1, 3):
                    xb = torch.randn(b, 3, img_size, img_size)
                    ob = sess.run(None, {"input": xb.numpy()})[0]
                    if ob.shape[0] != b:
                        ort_ok = False
                        errors.append(f"dynamic batch check failed for batch {b}: got {ob.shape}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"onnxruntime check failed: {type(exc).__name__}: {str(exc)[:200]}")

    return ExportResult(
        onnx_path=str(out_path),
        exporter=exporter,
        opset=opset,
        dynamic_batch=dynamic_batch,
        checker_ok=checker_ok,
        n_quantize_linear=n_q,
        n_dequantize_linear=n_dq,
        n_nodes=len(onnx_model.graph.node),
        ort_ok=ort_ok,
        ort_max_abs_diff=max_diff,
        ort_providers=providers,
        export_time_s=export_time,
        errors=errors,
    )


def build_trt_command(
    onnx_path: str | os.PathLike,
    engine_path: str | os.PathLike,
    precision: str = "int8",
    calib_cache: str | os.PathLike | None = None,
    min_batch: int = 1,
    opt_batch: int = 64,
    max_batch: int = 64,
    img_size: int = 224,
    input_name: str = "input",
    qdq_in_graph: bool | None = None,
    workspace_mb: int = 4096,
    extra_args: list[str] | None = None,
    no_tf32: bool | None = None,
) -> str:
    """Return the `trtexec` command string for Greene. Nothing is executed here.

    Engines are written with the `.engine` suffix (the bench harness expects it). Default profile:
    min 1, opt 64, max 64 (the batch-64 throughput engine); a separate batch-1 engine uses
    min = opt = max = 1 (see `canonical_engines`).

    precision:
      fp32  no precision flags, plus `--noTF32` by default so the fp32 engine is strict FP32.
      fp16  --fp16.
      int8  --int8 (plus --fp16 so non-INT8 layers fall back to FP16, the usual setup).
            With `calib_cache`, trtexec loads that cache (implicit quantization; the
            cache is produced by a first trtexec run with `--calib` on real images via
            an IInt8Calibrator script, or by polygraphy). Without a cache the ONNX graph
            must carry Q/DQ nodes (explicit quantization); otherwise trtexec picks
            random dynamic ranges and the engine timing is valid but its accuracy is
            garbage. Pass `qdq_in_graph` to get a warning when that would happen.
    """
    precision = precision.lower()
    if precision not in ("fp32", "fp16", "int8"):
        raise ValueError("precision must be fp32, fp16 or int8")
    if not str(engine_path).endswith(".engine"):
        raise ValueError(f"engine path must end with .engine (bench convention), got {engine_path}")
    if not (1 <= min_batch <= opt_batch <= max_batch):
        raise ValueError(f"need 1 <= min_batch <= opt_batch <= max_batch, got {min_batch}/{opt_batch}/{max_batch}")
    if no_tf32 is None:
        no_tf32 = precision == "fp32"
    shape = f"{input_name}:{{b}}x3x{img_size}x{img_size}"
    args = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--minShapes={shape.format(b=min_batch)}",
        f"--optShapes={shape.format(b=opt_batch)}",
        f"--maxShapes={shape.format(b=max_batch)}",
        f"--memPoolSize=workspace:{workspace_mb}M",
        "--warmUp=500",
        "--iterations=200",
        "--verbose",
    ]
    if no_tf32:
        args.append("--noTF32")
    if precision == "fp16":
        args.append("--fp16")
    elif precision == "int8":
        args += ["--int8", "--fp16"]
        if calib_cache is not None:
            args.append(f"--calib={calib_cache}")
        elif qdq_in_graph is False:
            warnings.warn(
                "int8 without a calibration cache and without Q/DQ nodes: trtexec will use random "
                "dynamic ranges (timing only, accuracy meaningless)",
                stacklevel=2,
            )
    if extra_args:
        args += list(extra_args)
    return " ".join(shlex.quote(a) for a in args)


# Canonical engine set under results/export_effb0/ (single source of truth; the sbatch scripts and
# docs use exactly these names, and tests check that they do).
#   name                     onnx                    precision  profile (min/opt/max)
ENGINE_SPECS: tuple[tuple[str, str, str, int, int, int], ...] = (
    ("student_fp32_b64.engine", "student_fp32.onnx", "fp32", 1, 64, 64),
    ("student_fp32_b1.engine", "student_fp32.onnx", "fp32", 1, 1, 1),
    ("student_fp16_b64.engine", "student_fp32.onnx", "fp16", 1, 64, 64),
    ("student_fp16_b1.engine", "student_fp32.onnx", "fp16", 1, 1, 1),
    ("student_int8_ptq_b64.engine", "student_qdq_ptq.onnx", "int8", 1, 64, 64),
    ("student_int8_ptq_b1.engine", "student_qdq_ptq.onnx", "int8", 1, 1, 1),
    ("student_int8_qat_b64.engine", "student_qdq_qat.onnx", "int8", 1, 64, 64),
    ("student_int8_qat_b1.engine", "student_qdq_qat.onnx", "int8", 1, 1, 1),
)


def canonical_engines(export_dir: str | os.PathLike, img_size: int = 224) -> list[dict]:
    """The engine set the quant sbatch builds, with the trtexec command for each (nothing is run)."""
    out = []
    for name, onnx_name, prec, mn, opt, mx in ENGINE_SPECS:
        onnx_path, engine_path = Path(export_dir) / onnx_name, Path(export_dir) / name
        out.append({
            "engine": str(engine_path), "onnx": str(onnx_path), "precision": prec,
            "min_batch": mn, "opt_batch": opt, "max_batch": mx,
            "command": build_trt_command(onnx_path, engine_path, precision=prec, min_batch=mn, opt_batch=opt,
                                         max_batch=mx, img_size=img_size,
                                         qdq_in_graph=True if prec == "int8" else None),
        })
    return out
