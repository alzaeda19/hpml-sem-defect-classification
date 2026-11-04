"""Harness tests: eager runner on resnet18 at 32 px, CPU only."""
from __future__ import annotations

import csv
import json
import math

import pytest
import timm
import torch

# Two OMP threads on the 2-core CI box spin-wait and make a resnet18 forward 30x slower.
torch.set_num_threads(1)

from semdefect.bench import BENCH_COLUMNS, BenchResult, backends, run_benchmark, run_parity
from semdefect.bench.harness import summarize


@pytest.fixture(scope="module")
def resnet18_tiny():
    torch.manual_seed(0)
    return timm.create_model("resnet18", pretrained=False, num_classes=6).eval()


def test_run_benchmark_writes_csv_and_meta(tmp_path, resnet18_tiny):
    runner = backends.TorchEagerRunner()
    out = tmp_path / "run"
    rows = run_benchmark(runner, resnet18_tiny, batch_sizes=(1, 2), img_size=32, warmup=2, iters=3,
                         device="cpu", seed=0, out_dir=out)
    assert len(rows) == 2 and all(isinstance(r, BenchResult) for r in rows)

    csv_path = out / "bench.csv"
    assert csv_path.exists()
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == BENCH_COLUMNS
        data = list(reader)
    assert len(data) == 2
    assert [int(d["batch_size"]) for d in data] == [1, 2]
    for d in data:
        p50, p90, p99 = (float(d[k]) for k in ("latency_p50_ms", "latency_p90_ms", "latency_p99_ms"))
        assert p99 >= p90 >= p50 > 0
        assert float(d["images_per_sec"]) > 0
        assert d["backend"] == "eager" and d["provider"] == "cpu" and d["precision"] == "fp32"
        assert int(d["warmup"]) == 2 and int(d["iters"]) == 3 and int(d["img_size"]) == 32
        assert d["peak_mem_mb"] == "nan" and d["memory_scope"] == "not_measured_cpu"
        assert float(d["model_size_mb"]) > 0
        assert d["device"] == "cpu"
    for r in rows:
        assert len(r.latencies_ms) == 3

    meta_path = out / "bench_meta.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    for key in ("torch_version", "cuda_version", "gpu_name", "driver_version", "cpu_model", "git_commit",
                "numerics", "memory_scope"):
        assert key in meta
    assert meta["torch_version"] == torch.__version__


def test_summarize_percentiles():
    lat = [1.0, 2.0, 3.0, 4.0, 100.0]
    s = summarize(lat, batch_size=4)
    assert s["latency_p50_ms"] == 3.0
    assert s["latency_p99_ms"] >= s["latency_p90_ms"] >= s["latency_p50_ms"]
    assert math.isclose(s["images_per_sec"], 4 / (3.0 / 1000.0))


def test_run_parity_identical_runner_passes(resnet18_tiny):
    a, b = backends.TorchEagerRunner(), backends.TorchEagerRunner()
    a.prepare(resnet18_tiny, 4, 32, "cpu")
    b.prepare(resnet18_tiny, 4, 32, "cpu")
    x = torch.randn(6, 3, 32, 32)
    res = run_parity(a, b, x, atol=1e-6, batch_size=4)
    assert res.n_images == 6
    assert res.max_abs_logit_diff == 0.0
    assert res.top1_agreement == 1.0 and res.passed
    a.teardown()
    b.teardown()


def test_run_parity_detects_disagreement(resnet18_tiny):
    class Shifted(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            out = self.m(x).clone()
            out[:, 0] += 1000.0  # force class 0 everywhere
            return out

    a, b = backends.TorchEagerRunner(), backends.TorchEagerRunner()
    a.prepare(resnet18_tiny, 4, 32, "cpu")
    b.prepare(Shifted(resnet18_tiny), 4, 32, "cpu")
    res = run_parity(a, b, torch.randn(4, 3, 32, 32), atol=1e-3)
    assert res.max_abs_logit_diff >= 1000.0 and not res.passed


def test_failed_batch_is_recorded_not_raised(tmp_path):
    class Boom(torch.nn.Module):
        def forward(self, x):
            if x.shape[0] > 1:
                raise RuntimeError("simulated OOM")
            return torch.zeros(x.shape[0], 6)

    rows = run_benchmark(backends.TorchEagerRunner(), Boom(), batch_sizes=(1, 2), img_size=8, warmup=1,
                         iters=2, device="cpu", out_dir=tmp_path)
    assert rows[0].latency_p50_ms > 0
    assert math.isnan(rows[1].latency_p50_ms) and "FAILED" in rows[1].notes
