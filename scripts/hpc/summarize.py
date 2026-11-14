"""Collect every result the HPC pipeline produced into results/hpc_summary.md (+ results/hpc_summary.json).

Run from the repo root: python scripts/hpc/summarize.py
Reads only files that exist; a missing stage shows up as "not run". Never reads or reports the test split.
"""
from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
from pathlib import Path

R = Path("results")


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def f(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def per_class_f1(m: dict) -> str:
    pc = (m or {}).get("per_class") or {}
    return ", ".join(f"{k} {v.get('f1', 0):.2f}" for k, v in pc.items() if isinstance(v, dict))


def collapse_warning(m: dict) -> str:
    """Flag a classifier whose accuracy is below always predicting the largest class (its macro-F1 is then noise)."""
    pc = ((m or {}).get("val") or m or {}).get("per_class") or {}
    support = [v.get("support", 0) for v in pc.values() if isinstance(v, dict)]
    acc = (m or {}).get("accuracy")
    if not support or not sum(support) or acc is None:
        return ""
    majority = max(support) / sum(support)
    if acc >= majority:
        return ""
    return (f"  - **WARNING: accuracy {acc:.3f} is below the majority-class rate {majority:.3f}: the model collapsed, "
            f"do not quote its F1**")


def bench_rows(run: str) -> list[dict]:
    p = R / run / "bench.csv"
    if not p.is_file():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


out: dict = {"host": platform.node(), "gpu": gpu_name()}
md = ["# HPC run summary", "", f"- Host: `{out['host']}`", f"- GPU: `{out['gpu']}`"]
try:
    import torch

    out["torch"] = torch.__version__
    md.append(f"- torch {torch.__version__}, CUDA build {torch.version.cuda}")
except Exception:
    pass

# -------------------------------------------------- stage status
st = R / "hpc_logs" / "stages.tsv"
if st.is_file():
    md += ["", "## Stage status (latest attempt per stage)", "", "| stage | status | seconds |", "| --- | --- | --- |"]
    latest = {}
    for line in st.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 4:
            latest[parts[1]] = parts
    for name, p in latest.items():
        md.append(f"| {name} | {p[2]} | {p[3]} |")
    out["stages"] = {k: v[2] for k, v in latest.items()}

# -------------------------------------------------- teacher
md += ["", "## Teacher (DINOv2 ViT-B/14, 224 px), validation split"]
teacher_runs = ["teacher_gpu_smoke", "teacher_dinov2_224"]
teacher_runs += sorted(p.name for p in R.glob("teacher_dinov2_224_*") if p.is_dir())   # extra / diagnostic runs
for run in teacher_runs:
    m = load(R / run / "metrics.json")
    if not m:
        md.append(f"- `{run}`: not run")
        continue
    out[run] = {k: m.get(k) for k in ("macro_f1_4", "macro_f1", "accuracy", "best_epoch", "epochs", "train_time_s",
                                      "num_params", "device")}
    md.append(f"- `{run}`: **val macro-F1 (4 classes) {f(m.get('macro_f1_4'))}**, macro-F1 (6) {f(m.get('macro_f1'))}, "
              f"accuracy {f(m.get('accuracy'))}; best epoch {m.get('best_epoch')}/{m.get('epochs')}; "
              f"train time {f(m.get('train_time_s'), 0)} s; device {m.get('device')}")
    md.append(f"  - per-class F1: {per_class_f1(m.get('val') or m)}")
    if w := collapse_warning(m):
        md.append(w)

# -------------------------------------------------- teacher profile
md += ["", "## Teacher inference profile (batch 32, 224 px)", "",
       "| dtype | p50 ms/batch | p99 ms/batch | images/s | peak memory MB |", "| --- | --- | --- | --- | --- |"]
for dt in ("fp32", "bf16"):
    m = load(R / f"teacher_profile_dinov2_vitb14_224_{dt}" / "metrics.json")
    if m:
        out[f"teacher_profile_{dt}"] = {k: m.get(k) for k in ("latency_ms_p50", "latency_ms_p99", "images_per_sec",
                                                             "peak_memory_mb")}
        md.append(f"| {dt} | {f(m.get('latency_ms_p50'), 2)} | {f(m.get('latency_ms_p99'), 2)} | "
                  f"{f(m.get('images_per_sec'), 1)} | {f(m.get('peak_memory_mb'), 0)} |")
    else:
        md.append(f"| {dt} | not run | | | |")

# -------------------------------------------------- benchmarks
md += ["", "## Benchmarks (harness: 20 warm-up + 100 timed iterations, CUDA-synchronised)"]
for run in ("bench_teacher_dinov2_224", "bench_student_effb0", "bench_student_effb0_compile"):
    rows = bench_rows(run)
    if not rows:
        md.append(f"- `{run}`: not run")
        continue
    out[run] = rows
    md += ["", f"**{run}**", "", "| backend | precision | batch | p50 ms | p99 ms | images/s | peak MB | memory scope |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r.get('backend')} | {r.get('precision')} | {r.get('batch_size')} | {r.get('latency_p50_ms')} | "
                  f"{r.get('latency_p99_ms')} | {r.get('images_per_sec')} | {r.get('peak_mem_mb')} | "
                  f"{r.get('memory_scope', '')} |")

t_rows = {int(r["batch_size"]): r for r in bench_rows("bench_teacher_dinov2_224")}
s_rows = {int(r["batch_size"]): r for r in bench_rows("bench_student_effb0")}
common = sorted(set(t_rows) & set(s_rows))
if common:
    md += ["", "**Student (FP32 eager) vs teacher (FP32 eager), same harness** (not yet the INT8 TensorRT target)", "",
           "| batch | throughput ratio | peak memory ratio (teacher / student) |", "| --- | --- | --- |"]
    for b in common:
        def ratio(a: str, b_: str) -> str:
            try:
                v = float(a) / float(b_)
            except (ValueError, ZeroDivisionError):
                return "n/a"
            return f"{v:.1f}x" if math.isfinite(v) else "n/a"

        md.append(f"| {b} | {ratio(s_rows[b]['images_per_sec'], t_rows[b]['images_per_sec'])} | "
                  f"{ratio(t_rows[b]['peak_mem_mb'], s_rows[b]['peak_mem_mb'])} |")

# -------------------------------------------------- distillation
md += ["", "## Distillation (EfficientNet-B0 student), validation split"]
for run in ("distill_effb0", "distill_effb0_ce_only"):
    m = load(R / run / "metrics.json")
    if not m:
        md.append(f"- `{run}`: not run")
        continue
    out[run] = {k: m.get(k) for k in ("macro_f1_4", "macro_f1", "accuracy", "teacher_macro_f1_4", "macro_f1_drop_points",
                                      "temperature", "alpha", "student_params", "train_time_s")}
    md.append(f"- `{run}` (T={m.get('temperature')}, alpha={m.get('alpha')}): **val macro-F1 (4) {f(m.get('macro_f1_4'))}** "
              f"vs teacher {f(m.get('teacher_macro_f1_4'))} (drop {f(m.get('macro_f1_drop_points'), 2)} points); "
              f"macro-F1 (6) {f(m.get('macro_f1'))}; params {m.get('student_params')}")
    md.append(f"  - per-class F1: {per_class_f1(m)}")
    if w := collapse_warning(m):
        md.append(w)

# -------------------------------------------------- quantization
md += ["", "## PTQ vs QAT (exported ONNX graphs scored on the validation split, ONNX Runtime CPU)"]
ev = R / "export_effb0" / "eval"
found = False
if ev.is_dir():
    md += ["", "| graph | label | macro-F1 (4) | macro-F1 (6) | accuracy | provider |", "| --- | --- | --- | --- | --- | --- |"]
    for p in sorted(ev.glob("*/metrics.json")):
        m = load(p) or {}
        found = True
        out[f"onnx_eval_{p.parent.name}"] = {k: m.get(k) for k in ("label", "macro_f1_4", "macro_f1", "accuracy")}
        md.append(f"| {p.parent.name} | {m.get('label')} | {f(m.get('macro_f1_4'))} | {f(m.get('macro_f1'))} | "
                  f"{f(m.get('accuracy'))} | {m.get('provider', m.get('providers', ''))} |")
if not found:
    md.append("- not run")
for name in ("qat_trained", "fp32_control"):
    for p in sorted((R / "export_effb0" / name).glob("*.json")) if (R / "export_effb0" / name).is_dir() else []:
        m = load(p) or {}
        if "val_macro_f1_4" in m or "best_step" in m:
            md.append(f"- `{name}`: steps {m.get('steps')}, best step {m.get('best_step')}, "
                      f"val macro-F1 (4) {f(m.get('val_macro_f1_4'))}")

md += ["", "_Speed numbers above are real A100 measurements only if the GPU line says A100. "
           "INT8 TensorRT engines are not part of this run yet._", ""]
(R / "hpc_summary.md").write_text("\n".join(md))
(R / "hpc_summary.json").write_text(json.dumps(out, indent=2, default=str))
print("\n".join(md))
print(f"\nwrote {R / 'hpc_summary.md'} and {R / 'hpc_summary.json'}")
