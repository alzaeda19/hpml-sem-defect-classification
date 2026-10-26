"""QAT tests: FX graph mode (or eager fallback) on resnet18, fake-quant export on efficientnet_b0.

CPU-only. Everything here exercises torch.ao CPU engines or the backend-independent
fake-quant path; nothing here says anything about GPU INT8 speed.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from semdefect.quant import (  # noqa: E402
    calibrate_fake_quant,
    convert_qat,
    export_onnx,
    insert_fake_quant,
    prepare_for_export,
    prepare_qat,
    qat_path,
)
from semdefect.quant.qat import available_backends  # noqa: E402

BACKEND = "fbgemm"


def _require_backend():
    engines = available_backends()
    if BACKEND not in engines:
        pytest.skip(f"torch.ao backend {BACKEND!r} unavailable on this box (supported: {engines})")


def _resnet18():
    # zero_init_last=False: timm zeroes the last BN gamma per block by default, which makes the
    # fused Conv+BN weight all zero and the per-channel fake-quant scale 0/0 = nan.
    return timm.create_model("resnet18", pretrained=False, num_classes=6, zero_init_last=False)


def test_prepare_qat_train_step_and_convert_resnet18():
    _require_backend()
    torch.manual_seed(0)
    model = _resnet18()
    x = torch.randn(2, 3, 32, 32)
    prepared = prepare_qat(model, x, backend=BACKEND)
    assert qat_path(prepared) in ("fx", "eager")
    prepared.train()
    opt = torch.optim.SGD(prepared.parameters(), lr=1e-3)
    out = prepared(x)
    assert out.shape == (2, 6)
    assert torch.isfinite(out).all()
    loss = torch.nn.functional.cross_entropy(out, torch.tensor([0, 5]))
    loss.backward()
    opt.step()

    int8 = convert_qat(prepared)
    with torch.no_grad():
        y = int8(torch.randn(2, 3, 32, 32))
    assert y.shape == (2, 6)
    assert torch.isfinite(y).all()
    quantized_modules = [m for m in int8.modules() if type(m).__module__.startswith("torch.ao.nn")]
    assert quantized_modules, "convert_qat produced no torch.ao quantized modules"


def test_fx_qat_prepared_model_exports_with_qdq(tmp_path):
    _require_backend()
    torch.manual_seed(0)
    prepared = prepare_qat(_resnet18(), torch.randn(2, 3, 32, 32), backend=BACKEND)
    if qat_path(prepared) != "fx":
        pytest.skip("FX QAT path unavailable for resnet18 here; eager fallback is not export-grade")
    prepared.train()
    prepared(torch.randn(2, 3, 32, 32)).sum().backward()
    frozen = prepare_for_export(prepared)
    res = export_onnx(frozen, 32, tmp_path / "r18_qat.onnx", example_batch=1)
    assert res.checker_ok, res.errors
    assert res.has_qdq, "FX QAT export carried no Q/DQ nodes"
    assert res.ort_ok, res.errors


def test_insert_fake_quant_efficientnet_b0_exports_qdq(tmp_path):
    torch.manual_seed(0)
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=6)
    fq = insert_fake_quant(model)
    stats = calibrate_fake_quant(fq, [torch.randn(1, 3, 32, 32) for _ in range(2)])
    assert stats["n_fake_quant_modules"] > 0
    # STE training step works without any torch.ao backend
    fq.train()
    out = fq(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 6)
    out.sum().backward()
    fq.eval()
    res = export_onnx(fq, 32, tmp_path / "effb0_fq.onnx", example_batch=1)
    assert res.exporter in ("legacy", "dynamo")
    assert res.checker_ok, res.errors
    assert res.n_quantize_linear > 0 and res.n_dequantize_linear > 0
    assert res.ort_ok, res.errors
    assert res.opset >= 13
