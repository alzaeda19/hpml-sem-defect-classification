"""CPU checks for the closeout scripts (figures, gap-fill summary, high-res bench, demo) and the
`--cudnn-benchmark` harness flag. Fixtures only: no GPU, no network, no real data."""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLOSEOUT = ROOT / "scripts" / "closeout"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------
def test_cudnn_benchmark_flag_off_reaches_numerics():
    torch = pytest.importorskip("torch")
    from semdefect.bench.harness import apply_numerics, build_parser

    base = ["--backend", "eager", "--model-kind", "student", "--model-name", "efficientnet_b0"]
    before = torch.backends.cudnn.benchmark
    try:
        assert build_parser().parse_args(base).cudnn_benchmark == "on"
        args = build_parser().parse_args(base + ["--cudnn-benchmark", "off"])
        assert args.cudnn_benchmark == "off"
        num = apply_numerics(tf32=False, cudnn_benchmark=args.cudnn_benchmark == "on")
        assert num["cudnn_benchmark"] is False
        assert num["cudnn_deterministic"] is False
        assert apply_numerics(tf32=False, cudnn_benchmark=True)["cudnn_benchmark"] is True
    finally:
        torch.backends.cudnn.benchmark = before


# ---------------------------------------------------------------------------------------------
def _bench_row(b, p50, p99, ips, mem, size):
    return {"latency_p50_ms": str(p50), "latency_p99_ms": str(p99), "images_per_sec": str(ips),
            "peak_mem_mb": str(mem), "model_size_mb": str(size), "batch_size": str(b)}


def test_results_table_from_fixture(tmp_path):
    fig = _load(CLOSEOUT / "make_results_figures.py", "make_results_figures")
    d = {
        "Teacher FP32 eager": {1: _bench_row(1, 4.0, 5.0, 250, 900, 327.0854),
                               64: _bench_row(64, 200, 210, 320.0, 940, 327.0854)},
        "CE FP32 eager": {1: _bench_row(1, 8.0, 9.0, 125, 919, 15.5808),
                          64: _bench_row(64, 16, 17, 3200.0, 1270, 15.5808)},
        "KD FP32 eager": {1: _bench_row(1, 8.0, 9.0, 125, 919, 15.5808),
                          64: _bench_row(64, 16, 17, 3200.0, 1270, 15.5808)},
        "CE BF16 eager": {1: _bench_row(1, 12.0, 13.0, 83, 31, 15.5808),
                          64: _bench_row(64, 13, 14, 4800.0, 447, 15.5808)},
        "_b1_compiled": {"p50": 2.0, "p99": 2.5},
        "CE TensorRT FP32": {1: {"p50": 1.0, "p99": 1.1}, 64: {"p50": 10.0, "p99": 10.5},
                             "size_mib": {1: 21.5608, 64: 18.83}},
        "CE TensorRT INT8 (Q/DQ)": {1: {"p50": 1.2, "p99": 1.3}, 64: {"p50": 9.0, "p99": 9.5},
                                    "size_mib": {1: None, 64: None}},
    }
    rows = fig.table(d)
    by = {r["configuration"]: r for r in rows}
    assert len(rows) == 7
    assert "quality_macro_f1_4cls" in rows[0] and "val_macro_f1_4cls" not in rows[0]
    assert by["Teacher FP32 eager"]["model_size_mb"] == 327.09
    assert by["CE FP32 eager"]["model_size_mb"] == 15.58
    assert by["CE FP32 eager"]["b64_speedup_vs_teacher"] == "10.00x"
    assert by["CE FP32 compiled"]["b64_img_s"] == ""
    assert by["CE TensorRT FP32"]["model_size_mb"] == "21.56/18.83"
    assert by["CE TensorRT INT8 (Q/DQ)"]["model_size_mb"] == ""  # no build log -> blank, never invented
    fig.write_table(rows, tmp_path)
    with (tmp_path / "results_table.csv").open() as f:
        hdr = next(csv.reader(f))
    assert "quality_macro_f1_4cls" in hdr and "model_size_mb" in hdr
    md = (tmp_path / "results_table.md").read_text()
    assert "Size MB" in md and md.count("\n") == 9


# ---------------------------------------------------------------------------------------------
def test_runpod_rows_and_kd_heatmap_from_fixture(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    fig = _load(CLOSEOUT / "make_results_figures.py", "make_results_figures_rp")
    assert fig.runpod_rows(tmp_path) == []  # no summary -> no rows, never invented

    def r(b, p50, ips, mem, scope="nvml_process"):
        return {"batch_size": str(b), "latency_p50_ms": str(p50), "latency_p99_ms": str(p50 + 1),
                "images_per_sec": str(ips), "peak_mem_mb": str(mem), "memory_scope": scope, "model_size_mb": "15.5"}
    bench = {"mem_teacher_fp32_nvml_process": [r(1, 5.0, 200, 400), r(64, 170, 400, 1200)],
             "trt10_fp32_b1": [r(1, 1.0, 1000, 50)], "trt10_fp32_b64": [r(64, 8.0, 8000, 600)]}
    (tmp_path / "summary.json").write_text(json.dumps({"bench": bench, "parity": {
        "trt10_fp32_b64": {"top1_agreement": 1.0, "n_images": 64}}}))
    rows = {x["configuration"]: x for x in fig.runpod_rows(tmp_path)}
    trt = rows["CE TensorRT 10.3 FP32 (Runpod)"]
    assert trt["hardware"] == fig.HW_RUNPOD and trt["b64_speedup_vs_teacher"] == "20.00x"
    assert trt["b1_p50_ms"] == 1.0 and trt["b64_peak_mem_mib"] == 600.0
    with (tmp_path / "kd-validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["temperature", "alpha", "macro_f1_4", "val_loss"])
        for i, t in enumerate((2, 4, 8)):
            for j, a in enumerate((0.5, 0.7, 0.9)):
                w.writerow([t, a, 0.97 + 0.001 * (i == j), 0.1 - 0.01 * i])
    assert fig.plot_kd_heatmap(tmp_path, tmp_path)
    assert (tmp_path / "kd_sweep_heatmap.png").is_file()


# ---------------------------------------------------------------------------------------------
def test_summarize_gapfill_fixture(tmp_path):
    pytest.importorskip("matplotlib")
    summ = _load(CLOSEOUT / "summarize_gapfill.py", "summarize_gapfill")
    run, out = tmp_path / "gapfill_x", tmp_path / "out"
    hdr = ["backend", "precision", "batch_size", "latency_p50_ms", "latency_p99_ms", "images_per_sec",
           "peak_mem_mb", "memory_scope", "notes"]
    for name, rows in (("mem_teacher_fp32_nvml", [["eager", "fp32", 1, 5, 6, 200, 1000, "nvml_process", ""]]),
                       ("mem_ce_fp32_nvml", [["eager", "fp32", 1, 8, 9, 125, 250, "nvml_process", ""]])):
        (run / name).mkdir(parents=True)
        with (run / name / "bench.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)
    (run / "hires").mkdir()
    with (run / "hires" / "hires_train_bench.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["img_size", "tokens", "config", "max_batch", "batch", "step_ms", "img_s", "peak_mem_mb"])
        w.writerow([224, 257, "fp32_math", 64, 8, 100.0, 80.0, 5000])
        w.writerow([224, 257, "bf16_flash", 128, 8, 40.0, 200.0, 2000])
        w.writerow([518, 1370, "fp32_math", 0, 8, "", "", ""])
        w.writerow([518, 1370, "bf16_flash", 32, 8, 150.0, 53.0, 9000])
    old = sys.argv
    sys.argv = ["summarize_gapfill.py", str(run), str(out)]
    try:
        assert summ.main() == 0
    finally:
        sys.argv = old
    for f in ("memory_table.md", "backends_table.md", "hires_table.md", "hires_max_batch.png",
              "hires_memory.png", "hires_throughput.png", "hires_step_time.png", "summary.json"):
        assert (out / f).is_file(), f
    mem = (out / "memory_table.md").read_text()
    assert "4.00x" in mem  # teacher 1000 MB / CE 250 MB, same scope and batch
    assert "OOM" in (out / "hires_table.md").read_text()
    assert set(json.loads((out / "summary.json").read_text())) >= {"bench", "hires"}


# ---------------------------------------------------------------------------------------------
def _run(args, timeout):
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=timeout)


@pytest.mark.slow
def test_hires_train_bench_smoke(tmp_path):
    pytest.importorskip("timm")
    r = _run([str(CLOSEOUT / "hires_train_bench.py"), "--smoke", "--out", str(tmp_path)], 600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp_path / "hires_train_bench.csv").is_file()


@pytest.mark.slow
def test_demo_smoke_headless(tmp_path):
    pytest.importorskip("timm")
    r = _run([str(ROOT / "scripts" / "demo" / "app.py"), "--smoke", "--headless-check", "--limit", "4"], 600)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout[r.stdout.index("{"):])
    s = out["summary"]
    assert len(out["runtimes"]) == 2
    assert s["n"] == 4
    for k in ("teacher", "student"):
        assert s[k]["p50"] > 0 and 0.0 <= s[k]["f1_4"] <= 1.0
    assert 0.0 <= s["agree"] <= 1.0 and s["speedup"] > 0
