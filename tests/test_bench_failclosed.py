"""Regression tests for the 2026-11-03 bench review: strict loading, fatal exits, real-image parity,
numerics flags, memory scope, provenance, canonical sbatch paths. CPU only, synthetic data."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
import torch

torch.set_num_threads(1)

from semdefect.bench import backends, harness, run_benchmark  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "mobilenetv3_small_100"


@pytest.fixture(scope="module")
def env(synthetic_root, synthetic_csv, tmp_path_factory):
    from semdefect.data import make_splits
    from semdefect.distill import build_student
    from semdefect.quant.export import export_onnx

    d = tmp_path_factory.mktemp("benchfc")
    split = d / "splits.json"
    make_splits(synthetic_csv, seed=42, out_json=split)
    torch.manual_seed(0)
    m = build_student(MODEL, num_classes=6, pretrained=False, img_size=32).eval()
    ck = d / "student.pt"
    torch.save({"student_state_dict": m.state_dict(), "student_name": MODEL, "img_size": 32}, ck)
    export_onnx(m, 32, d / "student_fp32.onnx")
    parity = ["--parity-csv", str(synthetic_csv), "--parity-root", str(synthetic_root),
              "--parity-split-file", str(split), "--parity-n", "8"]
    return {"dir": d, "ckpt": ck, "onnx": d / "student_fp32.onnx", "parity": parity, "split": split}


def _cli(env, *args):
    base = ["--batch-sizes", "1", "--img-size", "32", "--warmup", "1", "--iters", "2", "--device", "cpu",
            "--results-root", str(env["dir"] / "res")]
    return harness.main([*args, *base])


def test_load_model_pretrained_false_strict_no_fallback(env, tmp_path, monkeypatch):
    from semdefect.common.checkpoint import CheckpointError
    import semdefect.distill as distill

    seen = {}
    real = distill.build_student
    monkeypatch.setattr(distill, "build_student", lambda *a, **k: (seen.update(k), real(*a, **k))[1])
    m = harness.load_model(MODEL, str(env["ckpt"]), kind="student", img_size=32)
    assert seen["pretrained"] is False and m.semdefect_ckpt_info["key"] == "student_state_dict"
    bad = tmp_path / "bad.pt"
    sd = torch.load(env["ckpt"], weights_only=False)
    sd["student_state_dict"]["unexpected.weight"] = torch.zeros(1)
    torch.save(sd, bad)
    with pytest.raises(CheckpointError):
        harness.load_model(MODEL, str(bad), kind="student")
    with pytest.raises(CheckpointError):
        harness.load_model(MODEL, None, kind="student")
    monkeypatch.setattr(distill, "build_student", lambda *a, **k: (_ for _ in ()).throw(ValueError("no such model")))
    raw = tmp_path / "raw.pt"
    torch.save({"student_state_dict": torch.load(env["ckpt"], weights_only=False)["student_state_dict"]}, raw)
    with pytest.raises(ValueError):  # builder errors propagate: no timm fallback
        harness.load_model("nonexistent_model", str(raw), kind="student")


def test_missing_inputs_exit_2(env):
    assert _cli(env, "--backend", "ort", "--onnx", str(env["dir"] / "nope.onnx")) == 2
    assert _cli(env, "--backend", "eager", "--model-name", MODEL) == 2  # no --ckpt
    assert _cli(env, "--backend", "trt", "--engine", str(env["dir"] / "x.plan")) == 2
    assert _cli(env, "--backend", "eager", "--model-name", MODEL, "--ckpt", str(env["ckpt"]),
                "--precision", "bf16", "--parity-against-eager", "--parity-csv", str(env["dir"] / "no.csv")) == 2


def test_provider_mismatch_exit_2(env):
    assert _cli(env, "--backend", "ort", "--onnx", str(env["onnx"]),
                "--providers", "CUDAExecutionProvider,CPUExecutionProvider") == 2


def test_all_rows_failed_exit_3(env, monkeypatch):
    def boom(self, x):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(backends.TorchEagerRunner, "run", boom)
    assert _cli(env, "--backend", "eager", "--model-name", MODEL, "--ckpt", str(env["ckpt"]), "--run-name", "fail") == 3


def test_real_image_parity_primary_numerics_provenance(env):
    rc = _cli(env, "--backend", "ort", "--onnx", str(env["onnx"]), "--providers", "CPUExecutionProvider",
              "--model-name", MODEL, "--ckpt", str(env["ckpt"]), "--parity-against-eager", *env["parity"],
              "--run-name", "ortcpu")
    assert rc == 0
    out = env["dir"] / "res" / "ortcpu"
    par = json.loads((out / "parity.json").read_text())
    assert par["primary"]["input_kind"] == "real_images" and par["primary_input"]["split"] == "val"
    assert par["primary"]["top1_agreement"] == 1.0 and "rel_diff" in par["primary"]
    assert par["secondary_noise_diagnostic"]["input_kind"] == "noise_N01"
    meta = json.loads((out / "bench_meta.json").read_text())
    assert meta["numerics"]["cudnn_benchmark"] is True and meta["numerics"]["cudnn_deterministic"] is False
    assert meta["numerics"]["tf32_requested"] is False and meta["memory_scope"] == "not_measured_cpu"
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["bench"]["inputs"]["onnx"]["sha256"] and prov["split_file"]["sha256"]
    with open(out / "bench.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["memory_scope"] == "not_measured_cpu" and rows[0]["provider"] == "CPUExecutionProvider"


def test_tf32_flag_applied_and_recorded():
    n = harness.apply_numerics(tf32=True)
    assert n["matmul_allow_tf32"] and n["cudnn_allow_tf32"] and n["float32_matmul_precision"] == "high"
    n = harness.apply_numerics(tf32=False)
    assert not n["matmul_allow_tf32"] and n["float32_matmul_precision"] == "highest" and n["cudnn_benchmark"]


def test_nvml_meter_peak_minus_baseline_and_fail_closed(tmp_path):
    from semdefect.bench.memory import MemoryScopeError, NvmlProcess, make_memory_meter

    class P:
        def __init__(self, pid, used):
            self.pid, self.usedGpuMemory = pid, used

    class FakeNvml:
        used = [100 * 2**20]

        def nvmlInit(self):
            pass

        def nvmlDeviceGetHandleByIndex(self, i):
            return i

        def nvmlDeviceGetComputeRunningProcesses(self, h):
            return [P(42, self.used[0])]

    fake = FakeNvml()
    meter = NvmlProcess(nvml=fake, pid=42)
    tiny = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 4 * 4, 6)).eval()

    def grow():
        fake.used[0] += 10 * 2**20

    meter.sample = (lambda orig: (lambda: (grow(), orig())))(meter.sample)
    rows = run_benchmark(backends.TorchEagerRunner(), tiny, batch_sizes=(1,), img_size=4, warmup=1, iters=3,
                         device="cpu", memory_meter=meter)
    assert rows[0].memory_scope == "nvml_process" and math.isclose(rows[0].peak_mem_mb, 30.0)
    with pytest.raises(MemoryScopeError):
        NvmlProcess(nvml=fake, pid=7)  # NVML does not report this pid
    with pytest.raises(MemoryScopeError):
        make_memory_meter("nvml_process", torch.device("cpu"))


def test_bench_all_sbatch_canonical_and_fail_closed():
    s = (ROOT / "scripts/slurm/bench_all.sbatch").read_text()
    for p in ("results/teacher_dinov2_224/best.pt", "results/distill_effb0/best.pt", "results/export_effb0"):
        assert p in s
    assert "results/teacher/best.pt" not in s and "results/distill/best.pt" not in s
    assert "FAILED_REQUIRED" in s and "exit 1" in s and "OPTIONAL_RUNS" in s
    assert "--memory-scope" in s and "--tf32" in s and "--parity-split val" in s
    for name in ("bench_all", "bench_nsys", "quant_export_trt"):
        t = (ROOT / f"scripts/slurm/{name}.sbatch").read_text()
        assert "UNVERIFIED" in t and "mkdir -p logs" in t and "pyproject.toml" in t and "exit 2" in t
