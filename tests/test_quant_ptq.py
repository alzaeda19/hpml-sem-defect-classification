"""PTQ tests: FX static quantization on CPU plus the fp32 vs int8 comparison helper.

CPU INT8 only. These tests measure that the path runs, not that it is fast anywhere.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from semdefect.common.metrics import ClassificationReport  # noqa: E402
from semdefect.quant import compare_fp32_int8, ptq_cpu  # noqa: E402
from semdefect.quant.qat import available_backends  # noqa: E402

BACKEND = "fbgemm"


def _require_backend():
    engines = available_backends()
    if BACKEND not in engines:
        pytest.skip(f"torch.ao backend {BACKEND!r} unavailable on this box (supported: {engines})")


def _loader(n_batches: int, batch: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(batch, 3, 32, 32, generator=g), torch.randint(0, 6, (batch,), generator=g)) for _ in range(n_batches)]


@pytest.fixture(scope="module")
def fp32_and_int8():
    _require_backend()
    torch.manual_seed(0)
    model = timm.create_model("resnet18", pretrained=False, num_classes=6, zero_init_last=False).eval()
    int8, stats = ptq_cpu(model, _loader(8), backend=BACKEND, observer="minmax")
    return model, int8, stats


def test_ptq_cpu_returns_int8_model_and_stats(fp32_and_int8):
    model, int8, stats = fp32_and_int8
    assert stats["backend"] == BACKEND
    assert stats["n_calib_batches"] == 8
    assert stats["n_calib_images"] == 32
    assert stats["n_quantized_modules"] > 0
    assert "CPU" in stats["note"]
    quantized = [m for m in int8.modules() if type(m).__module__.startswith("torch.ao.nn.quantized") or type(m).__module__.startswith("torch.ao.nn.intrinsic.quantized")]
    assert quantized, "no int8 modules in converted model"
    with torch.no_grad():
        y = int8(torch.randn(2, 3, 32, 32))
    assert y.shape == (2, 6)
    assert torch.isfinite(y).all()


def test_compare_fp32_int8_reports(fp32_and_int8):
    model, int8, _ = fp32_and_int8
    cmp = compare_fp32_int8(model, int8, _loader(4, seed=1), num_classes=6)
    assert isinstance(cmp["fp32"], ClassificationReport)
    assert isinstance(cmp["int8"], ClassificationReport)
    assert isinstance(cmp["macro_f1_drop_points"], float)
    assert set(cmp["per_class_f1_delta"]) == {str(i) for i in range(6)}
    assert cmp["n_eval_images"] == 16
    assert "per_class" in cmp["fp32_dict"] and len(cmp["fp32_dict"]["per_class"]) == 6


def test_ptq_cpu_rejects_unknown_backend():
    with pytest.raises(ValueError):
        ptq_cpu(torch.nn.Linear(3, 6), [torch.randn(2, 3)], backend="tensorrt")
