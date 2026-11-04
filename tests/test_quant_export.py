"""ONNX export tests: fp32 resnet18, checker, onnxruntime CPU parity, dynamic batch, trtexec command."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from semdefect.quant import build_trt_command, count_qdq_nodes, export_onnx, onnxruntime_providers  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = timm.create_model("resnet18", pretrained=False, num_classes=6).eval()
    out = tmp_path_factory.mktemp("onnx") / "resnet18_fp32.onnx"
    res = export_onnx(model, 32, out, opset=17, dynamic_batch=True)
    return model, res


def test_export_fp32_checker_and_ort_parity(exported):
    model, res = exported
    assert res.exporter in ("legacy", "dynamo")
    assert res.checker_ok, res.errors
    assert res.ort_ok, res.errors
    assert res.ort_max_abs_diff is not None and res.ort_max_abs_diff < 1e-3
    assert res.n_quantize_linear == 0 and res.n_dequantize_linear == 0
    assert count_qdq_nodes(res.onnx_path) == (0, 0)
    assert "CPUExecutionProvider" in res.ort_providers


def test_dynamic_batch_accepts_1_and_3(exported):
    model, res = exported
    sess = ort.InferenceSession(res.onnx_path, providers=["CPUExecutionProvider"])
    for b in (1, 3):
        x = torch.randn(b, 3, 32, 32)
        with torch.no_grad():
            ref = model(x).numpy()
        out = sess.run(None, {"input": x.numpy()})[0]
        assert out.shape == (b, 6)
        assert np.abs(out - ref).max() < 1e-3


def test_onnxruntime_providers_lists_cpu():
    providers = onnxruntime_providers()
    assert "CPUExecutionProvider" in providers


def test_build_trt_command_int8():
    cmd = build_trt_command("/scratch/u/student.onnx", "/scratch/u/student_int8.engine", precision="int8", calib_cache="/scratch/u/calib.cache", min_batch=1, opt_batch=8, max_batch=32, img_size=224)
    assert cmd.startswith("trtexec ")
    assert "--int8" in cmd
    assert "--onnx=/scratch/u/student.onnx" in cmd
    assert "--saveEngine=/scratch/u/student_int8.engine" in cmd
    assert "--calib=/scratch/u/calib.cache" in cmd
    assert "--minShapes=input:1x3x224x224" in cmd
    assert "--maxShapes=input:32x3x224x224" in cmd
    fp16 = build_trt_command("a.onnx", "a.engine", precision="fp16")
    assert "--fp16" in fp16 and "--int8" not in fp16
    fp32 = build_trt_command("a.onnx", "a.engine", precision="fp32")
    assert "--fp16" not in fp32 and "--int8" not in fp32
    with pytest.warns(UserWarning):
        build_trt_command("a.onnx", "a.engine", precision="int8", qdq_in_graph=False)
    with pytest.raises(ValueError):
        build_trt_command("a.onnx", "a.engine", precision="bf16")


def test_build_trt_command_rejects_plan_and_defaults_to_b64():
    with pytest.raises(ValueError):
        build_trt_command("a.onnx", "a.plan", precision="fp16")
    cmd = build_trt_command("a.onnx", "a.engine", precision="fp16")
    assert "--optShapes=input:64x3x224x224" in cmd and "--maxShapes=input:64x3x224x224" in cmd
    assert "--noTF32" in build_trt_command("a.onnx", "a.engine", precision="fp32")
