"""Build the single results table and the README/slide figures from the archived A100 evidence.

Reads only archived measurements (no GPU needed):
    docs/closeout/evidence/*.tar.gz  ->  extracted with --extract, or pass --evidence <dir>

Writes to docs/closeout/figures/:
    results_table.csv / results_table.md   one row per optimization (proposal approach step 5)
    throughput_vs_batch.png                 images/s vs batch, teacher vs students
    latency_batch1.png                      batch-1 p50/p99 for every backend
    latency_vs_batch.png                    p50 and p99 latency vs batch, teacher / CE FP32 / CE BF16 eager
    per_class_f1.png, per_class_f1.md       held-out per-class F1 and support (frozen job 43337)
    pipeline.png                            study pipeline diagram for the deck (no data)
    memory_vs_batch.png                     PyTorch allocator peak vs batch
    roofline.png                            A100 roofline with measured points (proposal step 6)
    kd_sweep_heatmap.png                    KD T x alpha validation macro-F1 (Runpod sweep, docs/closeout/gapfill)

Rows marked A100-SXM4-80GB (Runpod) come from docs/closeout/gapfill/summary.json (written by
summarize_gapfill.py from the 2026-12-09 Runpod run with retrained weights); they are compared only with the
Runpod teacher, never with the archived A100-SXM4-40GB rows.

Every number is traced to a job ID in the table. FLOPs and bytes for the roofline are counted on
CPU from the model definitions (weights do not change FLOPs or bytes).

    PYTHONPATH=src python scripts/closeout/make_results_figures.py --extract
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVID = REPO / "docs" / "closeout" / "evidence"
GAPFILL = REPO / "docs" / "closeout" / "gapfill"
HW_BURST = "A100-SXM4-40GB (Burst, archived)"
HW_RUNPOD = "A100-SXM4-80GB (Runpod)"
HW_RUNPOD_CPU = "AMD EPYC 7713 CPU, 16 threads (Runpod host)"
OUT = REPO / "docs" / "closeout" / "figures"

# Fixed categorical order (validated: dataviz reference palette, light mode). Color follows the entity.
COLOR = {
    "Teacher FP32 eager": "#257de0",
    "CE FP32 eager": "#f47230",
    "KD FP32 eager": "#00b894",
    "CE BF16 eager": "#f2a600",
    "CE FP32 compiled": "#ee7fac",
    "CE TensorRT FP32": "#008a17",
    "CE TensorRT INT8 (Q/DQ)": "#6a4ce2",
}
MARKER = {k: m for k, m in zip(COLOR, "osD^vPX")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def read_bench(path: Path) -> dict[int, dict]:
    with path.open() as f:
        return {int(r["batch_size"]): r for r in csv.DictReader(f)}


def trt_times(path: Path) -> dict:
    recs = json.loads(path.read_text())
    ms = sorted(r["computeMs"] for r in recs)
    p99 = ms[min(len(ms) - 1, int(round(0.99 * (len(ms) - 1))))]
    return {"p50": statistics.median(ms), "p99": p99, "mean": statistics.fmean(ms)}


def engine_size_mib(build_log: Path) -> float | None:
    """'Created engine with size: X MiB' from a trtexec build log."""
    import re
    if not build_log.is_file():
        return None
    m = re.search(r"Created engine with size: ([0-9.]+) MiB", build_log.read_text(errors="replace"))
    return float(m.group(1)) if m else None


def load_holdout(ev: Path) -> dict:
    """Per-class F1, support and confusion per configuration from the frozen held-out summary (job 43337)."""
    p = ev / "sem-final-holdout-v1" / "summary.json"
    return json.loads(p.read_text())["results"] if p.is_file() else {}


def load(ev: Path) -> dict:
    d = {}
    m = ev / "fp32-matched-43136"
    d["Teacher FP32 eager"] = read_bench(m / "teacher" / "bench.csv")
    d["CE FP32 eager"] = read_bench(m / "student_ce" / "bench.csv")
    d["KD FP32 eager"] = read_bench(m / "student_kd" / "bench.csv")
    d["CE BF16 eager"] = read_bench(ev / "ce-ablation-43163" / "bf16_contiguous" / "bench.csv")
    # compiled batch 1: median over the three recorded jobs (README convention)
    comp = [read_bench(ev / j / "compiled_fp32" / "bench.csv")[1] for j in
            ("ce-batch1-compile-43186", "ce-compile-repeat-val-43201", "ce-batch1-compile-43209")]
    eag = [read_bench(ev / j / "eager_fp32" / "bench.csv")[1] for j in
           ("ce-batch1-compile-43186", "ce-compile-repeat-val-43201", "ce-batch1-compile-43209")]
    med = lambda rows, k: statistics.median(float(r[k]) for r in rows)  # noqa: E731
    d["_b1_compiled"] = {"p50": med(comp, "latency_p50_ms"), "p99": med(comp, "latency_p99_ms")}
    d["_b1_eager_paired"] = {"p50": med(eag, "latency_p50_ms"), "p99": med(eag, "latency_p99_ms")}
    t = ev / "sem-trt-paired-51645"
    for kind, name in (("fp32", "CE TensorRT FP32"), ("qdq", "CE TensorRT INT8 (Q/DQ)")):
        d[name] = {b: trt_times(t / f"{kind}-b{b}.times.json") for b in (1, 64)}
        d[name]["size_mib"] = {b: engine_size_mib(t / f"{kind}-b{b}.build.log") for b in (1, 64)}
    return d


def table(d: dict) -> list[dict]:
    T = d["Teacher FP32 eager"]
    t1, t64 = float(T[1]["latency_p50_ms"]), float(T[64]["images_per_sec"])
    rows = []

    def add(name, job, b1p50, b1p99, b64ips, mem64, mem_scope, f1, note="", size=""):
        rows.append({
            "configuration": name, "hardware": HW_BURST, "jobs": job, "model_size_mb": size,
            "b1_p50_ms": round(b1p50, 3) if b1p50 else "", "b1_p99_ms": round(b1p99, 3) if b1p99 else "",
            "b64_img_s": round(b64ips, 1) if b64ips else "",
            "b64_speedup_vs_teacher": f"{b64ips / t64:.2f}x" if b64ips else "",
            "b1_latency_vs_teacher": f"{t1 / b1p50:.2f}x" if b1p50 else "",
            "b64_peak_mem_mib": round(mem64, 1) if mem64 else "", "memory_scope": mem_scope,
            "quality_macro_f1_4cls": f1, "note": note})

    # Quality: held-out test four-class macro-F1 from the frozen one-shot evaluation (job 43337).
    for name, f1 in (("Teacher FP32 eager", "test 0.99671"), ("CE FP32 eager", "test 0.99377"),
                     ("KD FP32 eager", "test 0.99671")):
        r = d[name]
        add(name, "43136", float(r[1]["latency_p50_ms"]), float(r[1]["latency_p99_ms"]),
            float(r[64]["images_per_sec"]), float(r[64]["peak_mem_mb"]), "torch allocator", f1,
            size=round(float(r[1]["model_size_mb"]), 2))
    r = d["CE BF16 eager"]
    add("CE BF16 eager", "43163", float(r[1]["latency_p50_ms"]), float(r[1]["latency_p99_ms"]),
        float(r[64]["images_per_sec"]), float(r[64]["peak_mem_mb"]), "torch allocator", "test 0.99377",
        size=round(float(r[1]["model_size_mb"]), 2))
    c = d["_b1_compiled"]
    add("CE FP32 compiled", "43186, 43201, 43209", c["p50"], c["p99"], None, None, "",
        "test 0.99377 (frozen candidate)", "batch 1 only; median of 3 jobs",
        size=round(float(d["CE FP32 eager"][1]["model_size_mb"]), 2))
    # TensorRT memory is TRT-managed device memory after context creation (TENSORRT_51645.md), not the
    # allocator scope above. The INT8 engine has no held-out score (excluded before the freeze).
    # Batch-64 images/s as published in TENSORRT_51645.md (trtexec throughput), so the table matches the doc.
    for name, mem, ips in (("CE TensorRT FP32", 627, 6536.128), ("CE TensorRT INT8 (Q/DQ)", 255, 6641.344)):
        r = d[name]
        sz = r.get("size_mib", {})
        size = "/".join(f"{sz[b]:.2f}" for b in (1, 64) if sz.get(b)) if sz else ""
        add(name, "51645, 53287", r[1]["p50"], r[1]["p99"], ips, mem, "TRT-managed",
            "val 682/688 correct; no test score" if "INT8" in name else "val 688/688 parity",
            "GPU compute time only; size = engine MiB at batch 1/64", size=size)
    return rows


def _bench(summary: dict, run: str) -> dict[int, dict]:
    return {int(r["batch_size"]): r for r in summary.get("bench", {}).get(run, [])}


def _f1(path: Path) -> str:
    return f"{json.loads(path.read_text())['macro_f1_4']:.5f}" if path.is_file() else "n/a"


def runpod_rows(gapfill: Path) -> list[dict]:
    """Rows from the Runpod A100-SXM4-80GB gap-fill run (retrained weights), same columns as table().

    Ratios use the Runpod teacher FP32 eager row of the same memory scope (GPU) or the Runpod CPU teacher (CPU).
    Returns [] when the gap-fill summary is missing, so the archived table still builds on its own.
    """
    sp = gapfill / "summary.json"
    if not sp.is_file():
        return []
    sm = json.loads(sp.read_text())
    t_f1, s_f1 = _f1(gapfill / "teacher_224_metrics.json"), _f1(gapfill / "student_ce_metrics.json")
    onnx_f1 = _f1(gapfill / "onnx_eval_fp32_val.json")
    teach = {"nvml_process": _bench(sm, "mem_teacher_fp32_nvml_process"),
             "torch_allocator": _bench(sm, "mem_teacher_fp32_torch_allocator"),
             "cpu": _bench(sm, "cpu_teacher_fp32")}
    par = sm.get("parity", {})
    rows = []

    def add(name, run, hw, quality, note="", ref="nvml_process"):
        b = _bench(sm, run)
        if not b:
            return
        r1, r64 = b.get(1), b.get(64)
        t = teach[ref]
        ips = float(r64["images_per_sec"]) if r64 else None
        t64 = float(t[64]["images_per_sec"]) if 64 in t else None
        p50 = float(r1["latency_p50_ms"]) if r1 else None
        mem = float(r64["peak_mem_mb"]) if r64 and r64["peak_mem_mb"] not in ("", "nan") else None
        scope = (r64 or r1)["memory_scope"].replace("_", " ")
        rows.append({
            "configuration": name, "hardware": hw, "jobs": f"Runpod 2026-12-09 {run}",
            "model_size_mb": round(float((r1 or r64)["model_size_mb"]), 2),
            "b1_p50_ms": round(p50, 3) if p50 else "", "b1_p99_ms": round(float(r1["latency_p99_ms"]), 3) if r1 else "",
            "b64_img_s": round(ips, 1) if ips else "",
            "b64_speedup_vs_teacher": f"{ips / t64:.2f}x" if ips and t64 else "",
            "b1_latency_vs_teacher": f"{float(t[1]['latency_p50_ms']) / p50:.2f}x" if p50 and 1 in t else "",
            "b64_peak_mem_mib": round(mem, 1) if mem else "", "memory_scope": scope if mem else "",
            "quality_macro_f1_4cls": quality, "note": note})

    add("Teacher FP32 eager (Runpod)", "mem_teacher_fp32_nvml_process", HW_RUNPOD, f"val {t_f1} (retrained)",
        "reference for the Runpod rows")
    add("CE FP32 eager (Runpod)", "mem_ce_fp32_cudnnon_nvml_process", HW_RUNPOD, f"val {s_f1}", "cudnn.benchmark on")
    add("CE FP32 torch.compile, batch 1-64 sweep (Runpod)", "compile_ce_fp32_sweep", HW_RUNPOD,
        f"same weights as CE (val {s_f1})", "inductor default, cudnn.benchmark off", ref="torch_allocator")
    add("CE ORT CUDA FP32 (Runpod)", "ort_cuda_ce_fp32", HW_RUNPOD,
        f"same ONNX: val {onnx_f1} (ORT CPU eval)", "onnxruntime-gpu 1.22.0; in-process CUDA parity run failed")
    p = par.get("trt10_fp32_b64", {})
    trt_q = (f"val parity top-1 {p.get('top1_agreement')} on {p.get('n_images')} images" if p else "")
    b1, b64 = _bench(sm, "trt10_fp32_b1"), _bench(sm, "trt10_fp32_b64")
    if 1 in b1 and 64 in b64:  # fixed-shape engines, one per batch size: merge into one row
        sm["bench"]["_trt10_merged"] = [b1[1], b64[64]]
        add("CE TensorRT 10.3 FP32 (Runpod)", "_trt10_merged", HW_RUNPOD, trt_q,
            "fixed-shape engines (batch 1 and 64)")
        rows[-1]["jobs"] = "Runpod 2026-12-09 trt10_fp32_b1, trt10_fp32_b64"
        rows[-1]["model_size_mb"] = "/".join(f"{float(r['model_size_mb']):.2f}" for r in (b1[1], b64[64]))
    add("Teacher FP32 eager, CPU batch 1 (Runpod host)", "cpu_teacher_fp32", HW_RUNPOD_CPU, f"val {t_f1}",
        "CPU memory not measured", ref="cpu")
    add("CE FP32 eager, CPU batch 1 (Runpod host)", "cpu_student_fp32", HW_RUNPOD_CPU, f"val {s_f1}",
        "CPU memory not measured", ref="cpu")
    return rows


def write_table(rows, out: Path):
    with (out / "results_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hdr = ["Configuration", "Hardware", "Size MB", "B1 p50 ms", "B1 p99 ms", "B64 img/s", "B64 vs teacher",
           "B64 peak MiB (scope)", "Quality", "Jobs"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "|".join(["---", "---"] + ["---:"] * 6 + ["---", "---"]) + "|"]
    for r in rows:
        mem = f"{r['b64_peak_mem_mib']} ({r['memory_scope']})" if r["b64_peak_mem_mib"] else ""
        lines.append(f"| {r['configuration']} | {r.get('hardware', '')} | {r['model_size_mb']} | {r['b1_p50_ms']} | "
                     f"{r['b1_p99_ms']} | {r['b64_img_s']} | {r['b64_speedup_vs_teacher']} | {mem} | "
                     f"{r['quality_macro_f1_4cls']} | {r['jobs']} |")
    (out / "results_table.md").write_text("\n".join(lines) + "\n")


def plot_kd_heatmap(gapfill: Path, out: Path) -> bool:
    """3 x 3 temperature x alpha grid of validation four-class macro-F1 (Runpod KD sweep), single-hue scale."""
    p = gapfill / "kd-validation.csv"
    if not p.is_file():
        return False
    import matplotlib.pyplot as plt
    with p.open() as f:
        recs = list(csv.DictReader(f))
    temps = sorted({float(r["temperature"]) for r in recs})
    alphas = sorted({float(r["alpha"]) for r in recs})
    grid = [[next((float(r["macro_f1_4"]) for r in recs if float(r["temperature"]) == t
                   and float(r["alpha"]) == a), float("nan")) for a in alphas] for t in temps]
    # best cell: highest macro-F1, tie broken by lower validation loss (the sweep's own selection rule)
    best = min(recs, key=lambda r: (-float(r["macro_f1_4"]), float(r["val_loss"])))
    bt, ba = temps.index(float(best["temperature"])), alphas.index(float(best["alpha"]))
    ce = gapfill / "student_ce_metrics.json"
    ce_f1 = json.loads(ce.read_text())["macro_f1_4"] if ce.is_file() else None
    vals = [v for row in grid for v in row if v == v]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(grid, cmap="Blues", vmin=min(vals) - 0.004, vmax=max(vals) + 0.001, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            dark = v > (min(vals) + max(vals)) / 2
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=10.5,
                    color="white" if dark else INK, weight="bold" if (i, j) == (bt, ba) else "normal")
    ax.add_patch(plt.Rectangle((ba - 0.5, bt - 0.5), 1, 1, fill=False, ec=INK, lw=2, clip_on=False))
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{a:g}" for a in alphas], color=INK)
    ax.set_yticks(range(len(temps)))
    ax.set_yticklabels([f"{t:g}" for t in temps], color=INK)
    ax.set_xlabel("alpha (weight on the KD term)", color=INK2)
    ax.set_ylabel("Temperature T", color=INK2)
    sub = f"; CE student {ce_f1:.4f}" if ce_f1 is not None else ""
    ax.set_title(f"KD sweep: validation four-class macro-F1 (688 images{sub})\n"
                 "box = selected cell (tie broken by val loss); A100-80GB, Runpod",
                 loc="left", color=INK, fontsize=9.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(out / "kd_sweep_heatmap.png", dpi=160)
    plt.close(fig)
    return True


def _style(ax, plt):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_lines(d, key, ylabel, title, fname, names, logy=True):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for n in names:
        bs = sorted(d[n])
        ys = [float(d[n][b][key]) for b in bs]
        ax.plot(bs, ys, color=COLOR[n], lw=2, marker=MARKER[n], ms=7, mec="white", mew=1.5, label=n)
        ax.annotate(n.replace(" eager", ""), (bs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlim(0.8, 180)
    ax.set_xlabel("Batch size", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    _style(ax, plt)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=160)
    plt.close(fig)


def plot_latency_vs_batch(d):
    """p50 (solid) and p99 (dashed) per-batch latency vs batch size for the eager runs."""
    import matplotlib.pyplot as plt
    names = ["Teacher FP32 eager", "CE FP32 eager", "CE BF16 eager"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for n in names:
        bs = sorted(k for k in d[n] if isinstance(k, int))
        p50 = [float(d[n][b]["latency_p50_ms"]) for b in bs]
        p99 = [float(d[n][b]["latency_p99_ms"]) for b in bs]
        ax.plot(bs, p50, color=COLOR[n], lw=2, marker=MARKER[n], ms=7, mec="white", mew=1.5, label=f"{n} p50")
        ax.plot(bs, p99, color=COLOR[n], lw=1.2, ls="--", label=f"{n} p99")
        ax.annotate(n.replace(" eager", ""), (bs[-1], p50[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlim(0.8, 180)
    ax.set_xlabel("Batch size", color=INK2)
    ax.set_ylabel("Latency per batch, ms (log)", color=INK2)
    ax.set_title("Latency vs batch size, eager PyTorch, one A100 (solid p50, dashed p99)", loc="left",
                 color=INK, fontsize=10.5)
    _style(ax, plt)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "latency_vs_batch.png", dpi=160)
    plt.close(fig)


PER_CLASS_MODELS = (("teacher_eager_fp32_b1", "Teacher FP32 eager"), ("ce_eager_fp32_b1", "CE FP32 eager"),
                    ("ce_compiled_fp32_b1", "CE FP32 compiled"), ("kd_eager_fp32_b1", "KD FP32 eager"))


def per_class(holdout: dict):
    """Held-out per-class F1 table (md) and grouped bar chart, frozen job 43337."""
    import matplotlib.pyplot as plt
    if not holdout:
        return
    classes = list(holdout[PER_CLASS_MODELS[0][0]]["per_class"])
    support = [holdout[PER_CLASS_MODELS[0][0]]["per_class"][c]["support"] for c in classes]
    lines = ["| Model | " + " | ".join(f"{c} (n={n})" for c, n in zip(classes, support)) + " | 4-class | 6-class |",
             "|---|" + "---:|" * (len(classes) + 2)]
    for key, name in PER_CLASS_MODELS:
        r = holdout[key]
        lines.append(f"| {name} | " + " | ".join(f"{r['per_class'][c]['f1']:.4f}" for c in classes)
                     + f" | {r['macro_f1_4']:.6f} | {r['macro_f1']:.6f} |")
    (OUT / "per_class_f1.md").write_text(
        "Held-out test per-class F1, frozen one-shot evaluation (job 43337, 688 images).\n\n" + "\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    w = 0.8 / len(PER_CLASS_MODELS)
    for i, (key, name) in enumerate(PER_CLASS_MODELS):
        ys = [holdout[key]["per_class"][c]["f1"] for c in classes]
        xs = [j + (i - (len(PER_CLASS_MODELS) - 1) / 2) * w for j in range(len(classes))]
        ax.bar(xs, ys, width=w * 0.92, color=COLOR[name], edgecolor="white", lw=1, label=name)
        for x, y in zip(xs, ys):
            if y == 0:
                ax.text(x, 0.01, "0", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([f"{c.replace('_no_defect', ' (no defect)')}\nn={n}" for c, n in zip(classes, support)],
                       fontsize=8.5, color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 on held-out test", color=INK2)
    ax.set_title("Per-class F1, frozen held-out test (688 images; c2 and c5 have one image each)", loc="left",
                 color=INK, fontsize=10)
    _style(ax, plt)
    ax.grid(False, axis="x")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(OUT / "per_class_f1.png", dpi=160)
    plt.close(fig)


def plot_pipeline():
    """Boxes-and-arrows diagram of the study pipeline (deck figure; contains no measurements)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=color, lw=2))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, color=INK, weight="bold")
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7.6, color=INK2)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1.4, color=INK2))

    y, h, w = 2.35, 1.1, 1.62
    steps = [("Carinthia data", "4,591 SEM images\n4 px crop, seed-42 split", "#666666"),
             ("Teacher fine-tune", "DINOv2 ViT-B/14\nbf16, 224 px", COLOR["Teacher FP32 eager"]),
             ("Student", "EfficientNet-B0\nCE or KD", COLOR["CE FP32 eager"]),
             ("Compress", "PTQ vs QAT (W8A8)\nBF16", COLOR["CE TensorRT INT8 (Q/DQ)"]),
             ("Deploy", "torch.compile, ONNX\nORT, TensorRT", COLOR["CE TensorRT FP32"]),
             ("Benchmark", "batch 1-64, p50/p99\nmemory, roofline, Nsight", COLOR["CE FP32 compiled"])]
    xs = [0.1 + i * 1.65 for i in range(len(steps))]
    for x, (t, sub, c) in zip(xs, steps):
        box(x, y, w - 0.12, h, t, sub, c)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        arrow(x0 + w - 0.12, y + h / 2, x1, y + h / 2)
    box(xs[1], 0.45, w * 2 - 0.1, 1.05, "High-resolution training branch",
        "224 / 518 / 1022 px: FP32 math vs BF16 math vs\nBF16 FlashAttention (+ gradient checkpointing)",
        COLOR["CE BF16 eager"])
    arrow(xs[1] + (w - 0.12) / 2, y, xs[1] + (w - 0.12) / 2, 1.5)
    box(xs[4], 0.45, w * 2 - 0.1, 1.05, "Frozen held-out test + demo",
        "one-shot test of the frozen candidate;\nlaptop CPU teacher vs student demo", "#191919")
    arrow(xs[4] + (w - 0.12) / 2, y, xs[4] + (w - 0.12) / 2, 1.5)
    ax.text(0.1, 3.95, "Study pipeline", fontsize=11, color=INK, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.png", dpi=160)
    plt.close(fig)


def plot_b1(d):
    import matplotlib.pyplot as plt
    T = d["Teacher FP32 eager"][1]
    items = [("Teacher FP32 eager", float(T["latency_p50_ms"]), float(T["latency_p99_ms"])),
             ("CE FP32 eager", d["_b1_eager_paired"]["p50"], d["_b1_eager_paired"]["p99"]),  # paired with compile jobs
             ("CE FP32 compiled", d["_b1_compiled"]["p50"], d["_b1_compiled"]["p99"]),
             ("CE TensorRT FP32", d["CE TensorRT FP32"][1]["p50"], d["CE TensorRT FP32"][1]["p99"]),
             ("CE TensorRT INT8 (Q/DQ)", d["CE TensorRT INT8 (Q/DQ)"][1]["p50"],
              d["CE TensorRT INT8 (Q/DQ)"][1]["p99"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (n, p50, p99) in enumerate(items):
        ax.barh(i, p50, height=0.6, color=COLOR[n], edgecolor="white", lw=2)
        ax.plot([p50, p99], [i, i], color=INK2, lw=1)
        ax.plot([p99], [i], marker="|", color=INK2, ms=10)
        ax.text(p99 + 0.15, i, f"p50 {p50:.2f} / p99 {p99:.2f} ms", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([n for n, *_ in items], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(p99 for *_, p99 in items) * 1.55)
    ax.set_xlabel("Batch-1 GPU latency (ms, lower is better)", color=INK2)
    ax.set_title("Batch-1 latency, one A100 (warm forward, no transfers)", loc="left",
                 color=INK, fontsize=11)
    _style(ax, plt)
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "latency_batch1.png", dpi=160)
    plt.close(fig)


ENTITY = {"Teacher": "Teacher FP32 eager", "CE FP32": "CE FP32 eager", "CE BF16": "CE BF16 eager",
          "TRT FP32": "CE TensorRT FP32", "TRT INT8": "CE TensorRT INT8 (Q/DQ)"}
LABEL_OFFSET = {"Teacher FP32 b64": (8, -14), "Teacher FP32 b1": (8, -14), "CE FP32 b64": (-10, -14),
                "CE FP32 b1": (8, 0), "CE BF16 b64": (8, -12), "TRT FP32 b64": (-10, 8), "TRT INT8 b64": (6, -14)}


def _draw_roofline(pts, rl):
    import matplotlib.pyplot as plt
    import numpy as np
    hw = rl.HARDWARE["A100-40GB"]
    bw = hw["bandwidth_bytes_per_s"]
    ai = np.logspace(-0.5, 3.3, 300)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for prec, ls in (("fp32", "-"), ("bf16", "--"), ("int8", ":")):
        peak = hw["peak_flops"][prec]
        ax.plot(ai, np.minimum(peak, bw * ai) / 1e12, color=INK2, lw=1.2, ls=ls)
        ax.text(ai[-1], peak / 1e12 * 1.08, f"{prec.upper()} peak {peak / 1e12:.0f} TFLOP/s", ha="right",
                va="bottom", fontsize=8, color=INK2)
    ax.text(0.5, bw * 0.5 / 1e12 * 1.3, f"HBM {bw / 1e9:.0f} GB/s", rotation=33, fontsize=8, color=INK2)
    for label, pt in pts:
        ent = next(v for k, v in ENTITY.items() if label.startswith(k))
        mk = "o" if label.endswith("b64") else "s"
        ax.scatter([pt.intensity], [pt.achieved_flops_per_s / 1e12], s=60, color=COLOR[ent], marker=mk,
                   edgecolor="white", lw=1.5, zorder=5)
        dx, dy = LABEL_OFFSET.get(label, (8, 4))
        ax.annotate(label, (pt.intensity, pt.achieved_flops_per_s / 1e12), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.5, color=INK, ha="right" if dx < 0 else "left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 1500)
    ax.set_xlabel("Arithmetic intensity, FLOP / byte (eager byte estimate)", color=INK2)
    ax.set_ylabel("Achieved TFLOP/s (log)", color=INK2)
    ax.set_title("Roofline, A100-SXM4-40GB, 224 px forward (circle = batch 64, square = batch 1)",
                 loc="left", color=INK, fontsize=10.5)
    import matplotlib.pyplot as _p
    _style(ax, _p)
    fig.tight_layout()
    fig.savefig(OUT / "roofline.png", dpi=160)
    plt.close(fig)


def plot_roofline(d):
    import torch
    from semdefect.bench import roofline as rl
    from semdefect.distill.student import build_student
    from semdefect.teacher import build_teacher
    torch.set_grad_enabled(False)
    teacher = build_teacher("dinov2_vitb14", pretrained=False, img_size=224).eval()
    student = build_student("efficientnet_b0", num_classes=6, pretrained=False).eval()
    pts, summary = [], {}
    for label, model, name, b, prec in (
            ("Teacher FP32 b64", teacher, "Teacher FP32 eager", 64, "fp32"),
            ("Teacher FP32 b1", teacher, "Teacher FP32 eager", 1, "fp32"),
            ("CE FP32 b64", student, "CE FP32 eager", 64, "fp32"),
            ("CE FP32 b1", student, "CE FP32 eager", 1, "fp32"),
            ("CE BF16 b64", student, "CE BF16 eager", 64, "bf16")):
        fl = rl.count_flops(model, img_size=224, batch_size=1)
        by = rl.estimate_bytes(model, img_size=224, batch_size=b, dtype=prec)
        lat_s = float(d[name][b]["latency_p50_ms"]) / 1e3
        pt = rl.roofline_point(fl.flops_per_image * b, by.total_bytes, lat_s, precision=prec)
        pts.append((label, pt))
        summary[label] = dict(gflops_per_image=round(fl.gflops_per_image, 3), intensity=round(pt.intensity, 2),
                              achieved_tflops=round(pt.achieved_flops_per_s / 1e12, 3), counter=fl.counter)
    for label, name, b in (("TRT FP32 b64", "CE TensorRT FP32", 64), ("TRT INT8 b64", "CE TensorRT INT8 (Q/DQ)", 64)):
        prec = "int8" if "INT8" in label else "fp32"
        fl = rl.count_flops(student, img_size=224, batch_size=1)
        by = rl.estimate_bytes(student, img_size=224, batch_size=b, dtype=prec)
        pt = rl.roofline_point(fl.flops_per_image * b, by.total_bytes, d[name][b]["p50"] / 1e3, precision=prec)
        pts.append((label, pt))
        summary[label] = dict(intensity=round(pt.intensity, 2), achieved_tflops=round(pt.achieved_flops_per_s / 1e12, 3),
                              bytes_note="eager upper-bound byte estimate; fused engines move fewer bytes")
    _draw_roofline(pts, rl)
    (OUT / "roofline_points.json").write_text(json.dumps(summary, indent=2))


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", default=None, help="directory with the extracted evidence bundles")
    p.add_argument("--extract", action="store_true", help="extract docs/closeout/evidence/*.tar.gz to a temp dir")
    p.add_argument("--no-roofline", action="store_true")
    p.add_argument("--gapfill", default=str(GAPFILL), help="Runpod gap-fill summary dir (summarize_gapfill.py)")
    args = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    ev = Path(args.evidence) if args.evidence else None
    if args.extract or ev is None:
        ev = Path(tempfile.mkdtemp(prefix="sem-evidence-"))
        for t in sorted(EVID.glob("*.tar.gz")):
            with tarfile.open(t) as tf:
                try:
                    tf.extractall(ev, filter="data")
                except TypeError:  # Python without tarfile extraction filters (< 3.10.12)
                    tf.extractall(ev)
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(ev)
    rows = table(d) + runpod_rows(Path(args.gapfill))
    write_table(rows, OUT)
    plot_kd_heatmap(Path(args.gapfill), OUT)
    plot_lines(d, "images_per_sec", "Images / s (log)", "Throughput vs batch size, eager PyTorch, one A100",
               "throughput_vs_batch.png", ["Teacher FP32 eager", "CE FP32 eager", "CE BF16 eager"])
    plot_lines(d, "peak_mem_mb", "Peak allocator memory, MiB (log)",
               "Peak GPU memory vs batch size (PyTorch allocator scope)", "memory_vs_batch.png",
               ["Teacher FP32 eager", "CE FP32 eager", "CE BF16 eager"])
    plot_b1(d)
    plot_latency_vs_batch(d)
    per_class(load_holdout(ev))
    plot_pipeline()
    if not args.no_roofline:
        plot_roofline(d)
    print((OUT / "results_table.md").read_text())
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
