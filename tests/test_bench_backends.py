"""Backend tests: compile (runs or reports), ORT CPU parity with eager, TensorRT NotAvailable."""
from __future__ import annotations

import pytest
import timm
import torch

# Two OMP threads on the 2-core CI box spin-wait and make a resnet18 forward 30x slower.
torch.set_num_threads(1)

from semdefect.bench import NotAvailable, backends, make_runner, run_benchmark, run_parity

IMG = 32


@pytest.fixture(scope="module")
def resnet18_tiny():
    torch.manual_seed(0)
    return timm.create_model("resnet18", pretrained=False, num_classes=6).eval()


@pytest.fixture(scope="module")
def resnet18_onnx(tmp_path_factory, resnet18_tiny):
    path = tmp_path_factory.mktemp("onnx") / "resnet18_32.onnx"
    dummy = torch.randn(1, 3, IMG, IMG)
    torch.onnx.export(resnet18_tiny, (dummy,), str(path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    return path


def test_make_runner_factory():
    assert isinstance(make_runner("eager"), backends.TorchEagerRunner)
    assert isinstance(make_runner("ort", providers=["CPUExecutionProvider"]), backends.OnnxRuntimeRunner)
    with pytest.raises(ValueError):
        make_runner("nope")


def test_eager_runner_bf16_on_cpu_falls_back_with_note(resnet18_tiny):
    r = backends.TorchEagerRunner(precision="bf16", channels_last=True)
    r.prepare(resnet18_tiny, 2, IMG, "cpu")
    out = r.run(torch.randn(2, 3, IMG, IMG))
    assert out.shape == (2, 6) and out.dtype == torch.float32
    assert r.precision == "fp32" and any("bf16" in n for n in r.notes)
    r.teardown()


def test_compile_runner_runs_or_reports(tmp_path):
    # A tiny conv net keeps inductor's C++ codegen under a few seconds on a 2-core box;
    # resnet18 takes about a minute to compile here and would blow the test budget.
    torch.manual_seed(0)
    tiny = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(),
                               torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 6)).eval()
    r = backends.TorchCompileRunner(mode="default")
    rows = run_benchmark(r, tiny, batch_sizes=(1,), img_size=16, warmup=1, iters=2,
                         device="cpu", out_dir=tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row.backend == "compile"
    assert "compile_time_s=" in row.notes
    if r.compile_ok:
        assert row.latency_p50_ms > 0
        assert "fell back" not in row.notes
    else:
        # failure must be visible in notes, and the eager fallback must still produce timings
        assert "torch.compile failed" in row.notes
        assert row.latency_p50_ms > 0


def test_ort_cpu_matches_eager(resnet18_tiny, resnet18_onnx):
    ref = backends.TorchEagerRunner()
    ref.prepare(resnet18_tiny, 4, IMG, "cpu")
    cand = backends.OnnxRuntimeRunner(providers=["CPUExecutionProvider"], intra_op_threads=1)
    cand.prepare(resnet18_onnx, 4, IMG, "cpu")
    assert cand.provider == "CPUExecutionProvider"
    assert cand.model_size_mb > 0
    torch.manual_seed(1)
    x = torch.randn(8, 3, IMG, IMG)
    res = run_parity(ref, cand, x, atol=1e-3, batch_size=4)
    assert res.n_images == 8
    assert res.max_abs_logit_diff <= 1e-3, res
    assert res.top1_agreement == 1.0 and res.passed
    ref.teardown()
    cand.teardown()


def test_ort_gpu_provider_request_fails_closed(resnet18_onnx):
    """Regression: a requested CUDA/TensorRT EP that falls back to CPU must raise, not give a CPU row."""
    from semdefect.bench.backends import ProviderMismatch

    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        pytest.skip("onnxruntime-gpu present; the CPU-fallback path does not apply")
    r = backends.OnnxRuntimeRunner(providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    with pytest.raises(ProviderMismatch):
        r.prepare(resnet18_onnx, 1, IMG, "cpu")
    r2 = backends.OnnxRuntimeRunner(providers=["CPUExecutionProvider"])
    with pytest.raises(ProviderMismatch):
        r2.prepare(resnet18_onnx, 1, IMG, "cuda")  # device cuda but CPU EP active
    with pytest.raises(ProviderMismatch):  # through run_benchmark it is fatal, not a FAILED row
        run_benchmark(backends.OnnxRuntimeRunner(providers=["CUDAExecutionProvider"]), resnet18_onnx,
                      batch_sizes=(1,), img_size=IMG, warmup=1, iters=1, device="cpu")


def test_ort_bench_row(tmp_path, resnet18_onnx):
    rows = run_benchmark(backends.OnnxRuntimeRunner(providers=["CPUExecutionProvider"]), resnet18_onnx,
                         batch_sizes=(1, 2), img_size=IMG, warmup=1, iters=2, device="cpu", out_dir=tmp_path)
    assert [r.provider for r in rows] == ["CPUExecutionProvider"] * 2
    assert all(r.latency_p50_ms > 0 and r.model_size_mb > 0 for r in rows)


def test_tensorrt_runner_not_available_here(tmp_path):
    pytest.importorskip  # noqa: B018 - keep explicit: this test asserts the ABSENCE of tensorrt
    try:
        import tensorrt  # noqa: F401

        pytest.skip("tensorrt is installed on this machine; the NotAvailable path does not apply")
    except ImportError:
        pass
    fake = tmp_path / "x.engine"
    fake.write_bytes(b"\x00")
    r = backends.TensorRTRunner()
    with pytest.raises(NotAvailable):
        r.prepare(fake, 1, IMG, "cpu")


def test_tensorrt_unavailable_is_fatal_in_run_benchmark(tmp_path):
    """NotAvailable is a configuration error: run_benchmark raises instead of writing a FAILED row."""
    if _has_trt():
        pytest.skip("tensorrt installed")
    fake = tmp_path / "x.engine"
    fake.write_bytes(b"\x00")
    with pytest.raises(NotAvailable):
        run_benchmark(backends.TensorRTRunner(), fake, batch_sizes=(1,), img_size=IMG, warmup=1, iters=1,
                      device="cpu", out_dir=tmp_path / "out")


def _has_trt() -> bool:
    try:
        import tensorrt  # noqa: F401

        return True
    except ImportError:
        return False
