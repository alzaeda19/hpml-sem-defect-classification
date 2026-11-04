"""Quantization and export (workstream 4).

Two families of paths live here and must not be confused in any report:

1. PyTorch CPU INT8 (torch.ao, fbgemm / x86 / qnnpack engines). Used ONLY to measure
   the accuracy effect of INT8 quantization (PTQ vs QAT, per-class recovery). CPU INT8
   speed numbers say nothing about GPU INT8 acceleration.
2. GPU INT8 via TensorRT. The model must reach TensorRT either as an ONNX graph with
   QuantizeLinear / DequantizeLinear nodes (explicit precision, produced by the
   fake-quant path in `qat.py`) or as an FP32 ONNX graph plus a calibration cache
   (implicit precision, built with trtexec on Greene). Only a TensorRT engine run on an
   A100 is evidence of GPU INT8 speedup. See docs/EXPORT_FEASIBILITY.md.

Labelled workflows (`semdefect.quant.workflow`, CLI `python -m semdefect.quant.cli`):
"ptq_calibrated" (fake quant calibrated on fixed train-split ids, 0 training steps),
"qat_trained" (that model fine-tuned N steps, selected on val macro_f1_4) and
"fp32_control" (the fp32 student fine-tuned with the identical recipe).
"""
from .calibration import (
    CALIB_IDS_FILE,
    CalibrationError,
    calibration_dataset,
    select_calibration_ids,
    write_calibration_ids,
)
from .evaluate import evaluate_onnx, evaluate_torch, evaluate_trt_engine
from .export import (
    ENGINE_SPECS,
    ExportResult,
    build_trt_command,
    canonical_engines,
    count_qdq_nodes,
    export_onnx,
    onnxruntime_providers,
)
from .ptq import compare_fp32_int8, ptq_cpu
from .qat import (
    FakeQuantConv2d,
    FakeQuantLinear,
    calibrate_fake_quant,
    convert_qat,
    insert_fake_quant,
    prepare_for_export,
    prepare_qat,
    qat_path,
)

__all__ = [
    "CALIB_IDS_FILE",
    "CalibrationError",
    "ENGINE_SPECS",
    "canonical_engines",
    "calibration_dataset",
    "evaluate_onnx",
    "evaluate_torch",
    "evaluate_trt_engine",
    "select_calibration_ids",
    "write_calibration_ids",
    "ExportResult",
    "FakeQuantConv2d",
    "FakeQuantLinear",
    "build_trt_command",
    "calibrate_fake_quant",
    "compare_fp32_int8",
    "convert_qat",
    "count_qdq_nodes",
    "export_onnx",
    "insert_fake_quant",
    "onnxruntime_providers",
    "prepare_for_export",
    "prepare_qat",
    "ptq_cpu",
    "qat_path",
]
