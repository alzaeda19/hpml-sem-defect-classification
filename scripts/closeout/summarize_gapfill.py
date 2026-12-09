"""Summarize a gpu_gapfill.sh run into tables and figures.

    PYTHONPATH=src python scripts/closeout/summarize_gapfill.py <results/gapfill_xxx> <docs/closeout/gapfill>

Reads whatever steps finished and writes to the output dir:
    memory_table.md          batch 1 / 64 latency, throughput and peak memory per configuration and scope,
                             with the ratio to the teacher FP32 eager row of the same scope
    backends_table.md        every */bench.csv row (eager, compile sweep, ORT CUDA, ORT CPU, CPU eager, TensorRT
                             FP32 per TRT version), with real-image parity from parity.json when present
    hires_table.md           high-resolution training feasibility per resolution and configuration
    hires_max_batch.png, hires_memory.png, hires_throughput.png, hires_step_time.png
                             largest batch, peak memory, training img/s and step time per configuration
    kernel_mix.md + kernel_mix.png   Nsight kernel time by precision class (name heuristic, labelled as such)
    native_resolution.md     224 px vs 476 px teacher validation metrics (if the native run finished)
    summary.json             everything above as data
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CFG_COLOR = {"fp32_math": "#257de0", "bf16_math": "#f47230", "bf16_flash": "#00b894", "bf16_flash_ckpt": "#f2a600"}
CFG_LABEL = {"fp32_math": "FP32, standard attention", "bf16_math": "BF16, standard attention",
             "bf16_flash": "BF16 + FlashAttention", "bf16_flash_ckpt": "BF16 + Flash + grad ckpt"}
PREC_COLOR = {"INT8 tensor core": "#6a4ce2", "FP16/BF16 tensor core": "#f47230", "TF32 tensor core": "#00b894",
              "FP32 / other (CUDA cores)": "#257de0"}


def rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def md(table: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in table]
    return "\n".join(out) + "\n"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


STALE_NOTE = "TensorRTRunner execution path untested on the dev box; validate with run_parity on A100"


def clean_notes(note: str, parity: dict | None) -> str:
    """Drop the dev-box TensorRT placeholder, keep only the last cumulative compile_time_s, add parity."""
    parts = [p.strip() for p in (note or "").replace(STALE_NOTE, "").split(";") if p.strip()]
    comp = [p for p in parts if p.startswith("compile_time_s=")]
    parts = [p for p in parts if not p.startswith("compile_time_s=")] + comp[-1:]
    if parity:
        pr = parity.get("primary", {})
        parts.append(f"real-image parity vs eager: top-1 {pr.get('top1_agreement')} on {pr.get('n_images')} val "
                     f"images, max |logit diff| {pr.get('max_abs_logit_diff', float('nan')):.2e}")
    return "; ".join(parts)


def bench_tables(run: Path, out: Path, summary: dict):
    found, parity = {}, {}
    for csvp in sorted(run.glob("*/bench.csv")):
        for r in rows(csvp):
            found.setdefault(csvp.parent.name, []).append(r)
        pj = csvp.parent / "parity.json"
        if pj.is_file():
            parity[csvp.parent.name] = json.loads(pj.read_text())
    if not found:
        return
    for name, rs in found.items():
        for r in rs:
            r["notes"] = clean_notes(r.get("notes", ""), parity.get(name))
    summary["bench"] = found
    summary["parity"] = {k: v.get("primary", {}) for k, v in parity.items()}
    # memory table: one line per (run, batch)
    ref = {}
    for name, rs in found.items():
        if name.startswith("mem_teacher_fp32_"):
            for r in rs:
                ref[(r["memory_scope"], r["batch_size"])] = (float(r["peak_mem_mb"]), float(r["images_per_sec"]))
    table = []
    for name, rs in sorted(found.items()):
        for r in rs:
            mem, ips = float(r["peak_mem_mb"] or "nan"), float(r["images_per_sec"])
            base = ref.get((r["memory_scope"], r["batch_size"]))
            mem_ratio = f"{base[0] / mem:.2f}x" if base and mem == mem and mem > 0 else ""
            ips_ratio = f"{ips / base[1]:.2f}x" if base else ""
            backend = r["backend"]
            if r.get("provider") and r["provider"] not in ("cuda", "cpu"):
                backend = f"{backend} ({r['provider']})"
            table.append([name, backend, r["precision"], r["batch_size"], r["latency_p50_ms"],
                          r["latency_p99_ms"], f"{ips:.1f}", f"{mem:.0f}" if mem == mem else "n/a",
                          r["memory_scope"], mem_ratio, ips_ratio, r.get("notes", "")])
    hdr = ["run", "backend", "precision", "batch", "p50 ms", "p99 ms", "img/s", "peak MB", "scope",
           "teacher/this memory", "this/teacher img/s", "notes"]
    gpu = summary.get("device.csv", "").splitlines()[1].split(",")[0] if "device.csv" in summary else ""
    pre = (f"GPU rows: {gpu}. CPU rows (scope not_measured_cpu) ran on the same host's CPU. Ratios compare "
           "with the teacher FP32 eager row of the same memory scope and batch.\n\n") if gpu else ""
    (out / "backends_table.md").write_text(pre + md(table, hdr))
    mem_only = [t for t in table if t[0].startswith(("mem_", "trt", "ort_cuda", "compile"))]
    (out / "memory_table.md").write_text(pre + md(mem_only, hdr))


def hires(run: Path, out: Path, summary: dict):
    p = run / "hires" / "hires_train_bench.csv"
    if not p.is_file():
        return
    rs = rows(p)
    summary["hires"] = rs
    table = [[r["img_size"], r["tokens"], CFG_LABEL.get(r["config"], r["config"]), r["max_batch"], r["batch"],
              r.get("step_ms") or "OOM", r.get("img_s") or "OOM", r.get("peak_mem_mb") or "OOM"] for r in rs]
    (out / "hires_table.md").write_text(md(table, ["px", "tokens", "config", "max batch (pow2)", "timed batch",
                                                     "step ms", "img/s", "peak MB"]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = sorted({int(r["img_size"]) for r in rs})
    cfgs = [c for c in CFG_COLOR if any(r["config"] == c for r in rs)]
    for key, fname, ylabel, title in (
            ("max_batch", "hires_max_batch.png", "Largest batch that fits (log2)",
             "Largest training batch on one A100-80GB, DINOv2 ViT-B/14"),
            ("peak_mem_mb", "hires_memory.png", "Peak allocator memory, MB (log)",
             "Training-step peak memory at a common batch per resolution"),
            ("img_s", "hires_throughput.png", "Training images / s (log)",
             "Training throughput at a common batch per resolution"),
            ("step_ms", "hires_step_time.png", "Training step time, ms (log)",
             "Training step time at a common batch per resolution")):
        fig, ax = plt.subplots(figsize=(7.4, 4.2))
        w = 0.8 / len(cfgs)
        for i, c in enumerate(cfgs):
            xs, ys = [], []
            for j, px in enumerate(res):
                r = next((r for r in rs if r["config"] == c and int(r["img_size"]) == px), None)
                v = r.get(key) if r else None
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = None
                xs.append(j + (i - (len(cfgs) - 1) / 2) * w)
                ys.append(v)
                if not v:
                    ax.text(xs[-1], 1, "OOM", ha="center", va="bottom", fontsize=7.5, color=INK2, rotation=90)
            ax.bar([x for x, y in zip(xs, ys) if y], [y for y in ys if y], width=w * 0.92,
                   color=CFG_COLOR[c], label=CFG_LABEL[c], edgecolor="white", lw=1)
        ax.set_yscale("log", base=2 if key == "max_batch" else 10)
        ax.set_xticks(range(len(res)))
        ax.set_xticklabels([f"{px} px\n{(px // 14) ** 2 + 1} tokens" for px in res], color=INK)
        ax.set_ylabel(ylabel, color=INK2)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        style(ax)
        ax.grid(False, axis="x")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(out / fname, dpi=160)
        plt.close(fig)


def classify(name: str) -> str:
    n = name.lower()
    if re.search(r"i8i8|imma|int8|_i8|s8s8|i8816|8816", n):
        return "INT8 tensor core"
    if re.search(r"bf16|f16|h16|hmma|16816|1688gemm|_h1688|fp16|half", n):
        return "FP16/BF16 tensor core"
    if re.search(r"tf32", n):
        return "TF32 tensor core"
    return "FP32 / other (CUDA cores)"


def kernels(run: Path, out: Path, summary: dict):
    files = sorted((run / "nsys").glob("*cuda_gpu_kern_sum*.csv"))
    if not files:
        return
    mix = {}
    for f in files:
        prof = f.name.split("_cuda_gpu_kern_sum")[0]
        tot = {}
        for r in rows(f):
            t = float(r.get("Total Time (ns)") or 0)
            tot[classify(r.get("Name", ""))] = tot.get(classify(r.get("Name", "")), 0) + t
        s = sum(tot.values()) or 1
        mix[prof] = {k: round(100 * v / s, 1) for k, v in tot.items()}
    summary["kernel_mix_percent"] = mix
    cats = list(PREC_COLOR)
    (out / "kernel_mix.md").write_text(
        "Share of GPU kernel time by kernel-name class (heuristic on cuBLAS/cuDNN/TensorRT kernel names).\n\n"
        + md([[p] + [mix[p].get(c, 0.0) for c in cats] for p in mix], ["profile"] + cats))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(mix) + 1.6))
    for i, p in enumerate(mix):
        left = 0
        for c in cats:
            v = mix[p].get(c, 0.0)
            if v:
                ax.barh(i, v, left=left, color=PREC_COLOR[c], edgecolor="white", lw=2, height=0.62,
                        label=c if i == 0 or c not in [h.get_label() for h in ax.patches] else None)
                left += v
    ax.set_yticks(range(len(mix)))
    ax.set_yticklabels(list(mix), fontsize=8.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of GPU kernel time (%)", color=INK2)
    ax.set_title("Where GPU time goes: kernel precision class (Nsight Systems, name heuristic)", loc="left",
                 color=INK, fontsize=10)
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), fontsize=8, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, -0.5 - 0.02 * len(mix)), ncol=2)
    style(ax)
    ax.grid(False, axis="y")
    fig.tight_layout()
    fig.savefig(out / "kernel_mix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def native(run: Path, out: Path, summary: dict, run_root: Path):
    m476 = run / "teacher_dinov2_476_gapfill" / "metrics.json"
    m224 = run_root / "teacher_gapfill_224" / "metrics.json"
    if not m476.is_file():
        return
    keys = ("macro_f1_4", "macro_f1", "accuracy", "best_epoch")
    rs = []
    for label, p in (("224 px (2.1x downsample)", m224), ("476 px (native, 34x34 patches)", m476)):
        if p.is_file():
            d = json.loads(p.read_text())
            rs.append([label] + [d.get(k, "") for k in keys])
    summary["native_resolution"] = rs
    (out / "native_resolution.md").write_text(md(rs, ["teacher input", "val macro-F1 (4)", "val macro-F1 (6)",
                                                       "val accuracy", "best epoch"]))


def main() -> int:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for part in ("device.csv", "versions.txt", "checkpoints.sha256"):
        if (run / part).is_file():
            summary[part] = (run / part).read_text().strip()
    bench_tables(run, out, summary)
    hires(run, out, summary)
    kernels(run, out, summary)
    native(run, out, summary, run.parent)
    for f in ("trt/engines.json",):
        if (run / f).is_file():
            summary["trt_engines"] = json.loads((run / f).read_text())
    kd = run.parent / "kd_sweep_runpod" / "kd-validation.csv"
    if kd.is_file():
        summary["kd_sweep"] = rows(kd)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("wrote", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
