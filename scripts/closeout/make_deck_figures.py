"""Slide charts in the deck's NYU-purple style (docs/closeout/deck_figures/).

Numbers are read from the archived evidence table (docs/closeout/figures/results_table.csv, Burst A100-40GB)
and from the Runpod gap-fill outputs (A100-SXM4-80GB). Each chart states its hardware source.

    python scripts/closeout/make_deck_figures.py --runpod <runpod_results dir>
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PURPLE, MID, LIGHT, PALE, GREY, INK, MUTED = "#57068c", "#8a5cb8", "#c4a8de", "#e6daf0", "#aaa0b2", "#2b2c30", "#71717b"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15, "axes.edgecolor": "#d0d0d4",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out: Path):
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def bench(run_dir: Path, batch: int) -> dict:
    with (run_dir / "bench.csv").open() as fh:
        for r in csv.DictReader(fh):
            if int(r["batch_size"]) == batch:
                return {k: float(r[k]) for k in ("latency_p50_ms", "images_per_sec", "peak_mem_mb")}
    raise KeyError(f"{run_dir} batch {batch}")


def fig_throughput(repo: Path, out: Path):
    rows = {r["configuration"]: r for r in csv.DictReader((repo / "docs/closeout/figures/results_table.csv").open())}
    keys = [("Teacher FP32 eager", "Teacher · PyTorch FP32"), ("CE FP32 eager", "Student · PyTorch FP32"),
            ("KD FP32 eager", "Student (KD) · PyTorch FP32"), ("CE BF16 eager", "Student · PyTorch BF16"),
            ("CE TensorRT FP32", "Student · TensorRT FP32"), ("CE TensorRT INT8 (Q/DQ)", "Student · TensorRT INT8")]
    col = "b64_img_s"
    vals = [float(rows[k][col]) for k, _ in keys]
    base = vals[0]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(keys))[::-1]
    colors = [GREY, LIGHT, LIGHT, MID, PURPLE, PURPLE]
    ax.barh(y, vals, color=colors, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 80, yi, f"{v:,.0f} img/s   {v / base:.1f}×", va="center", fontsize=15, color=INK,
                fontweight="bold" if v / base > 2 else "normal")
    ax.set_yticks(y, [lab for _, lab in keys])
    ax.set_xlim(0, max(vals) * 1.32)
    ax.set_xlabel("Images per second at batch 64 (224 px)")
    ax.grid(axis="x", color="#ececef")
    ax.set_axisbelow(True)
    ax.set_title("Throughput vs the DINOv2 teacher  ·  A100-40GB (Burst)", loc="left", color=INK, fontsize=17)
    save(fig, out)


def fig_memory(runpod: Path, out: Path):
    g = runpod / "gapfill_runpod"
    series = [("Teacher\nPyTorch FP32", "mem_teacher_fp32_nvml_process", GREY),
              ("Student\nPyTorch FP32", "mem_ce_fp32_cudnnoff_nvml_process", LIGHT),
              ("Student\nPyTorch BF16", "mem_ce_bf16_cudnnoff_nvml_process", MID),
              ("Student\nORT CUDA", "ort_cuda_ce_fp32", MID),
              ("Student\nTensorRT FP32", None, PURPLE)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
    for ax, b in zip(axes, (1, 64)):
        vals = []
        for lab, d, c in series:
            if d is None:
                d = "trt10_fp32_b1" if b == 1 else "trt10_fp32_b64"
            vals.append(bench(g / d, b)["peak_mem_mb"])
        x = np.arange(len(series))
        ax.bar(x, vals, color=[c for *_, c in series], width=0.62)
        t = vals[0]
        ax.axhline(t / 4, color=PURPLE, ls="--", lw=1.6, label="4× less than teacher (proposal target)", zorder=1)
        for xi, v in zip(x, vals):
            ax.text(xi, v + t * 0.02, f"{v:,.0f}" + ("" if xi == 0 else f"\n{t / v:.1f}× less"),
                    ha="center", va="bottom", fontsize=12.5, color=INK, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
        ax.set_xticks(x, [s[0] for s in series], fontsize=12)
        ax.set_ylim(0, t * 1.3)
        ax.set_title(f"Batch {b}", loc="left", fontsize=17, color=INK)
        ax.grid(axis="y", color="#ececef")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Peak GPU memory, whole process (MB)")
    axes[1].legend(frameon=False, fontsize=13, loc="upper right")
    fig.suptitle("Inference memory (NVML process scope, cuDNN autotune off)  ·  A100-80GB (Runpod)",
                 x=0.01, ha="left", fontsize=17, color=INK)
    fig.tight_layout()
    save(fig, out)


def fig_hires(runpod: Path, out: Path):
    rows = list(csv.DictReader((runpod / "gapfill_runpod/hires/hires_train_bench.csv").open()))
    cfgs = [("fp32_math", "FP32, standard attention", GREY), ("bf16_math", "BF16, standard attention", LIGHT),
            ("bf16_flash", "BF16 + FlashAttention", MID), ("bf16_flash_ckpt", "BF16 + Flash + grad checkpointing", PURPLE)]
    sizes = [224, 518, 1022]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    w = 0.2
    for i, (key, lab, c) in enumerate(cfgs):
        mb = [int(next(r for r in rows if r["config"] == key and int(r["img_size"]) == s)["max_batch"]) for s in sizes]
        mem = [float(next(r for r in rows if r["config"] == key and int(r["img_size"]) == s)["peak_mem_mb"]) / 1024
               for s in sizes]
        x = np.arange(3) + (i - 1.5) * w
        axes[0].bar(x, mb, w, color=c, label=lab)
        axes[1].bar(x, mem, w, color=c, label=lab)
        for xi, v in zip(x, mb):
            axes[0].text(xi, v * 1.08, str(v), ha="center", fontsize=11.5, color=INK)
    axes[0].set_yscale("log", base=2)
    axes[0].set_ylim(1, 1024)
    axes[0].set_title("Largest training batch that fits in 80 GB", loc="left", fontsize=16, color=INK)
    tb = {s: next(r for r in rows if int(r["img_size"]) == s)["batch"] for s in sizes}
    axes[1].set_title(f"Peak memory at a common batch ({tb[224]} / {tb[518]} / {tb[1022]})", loc="left",
                      fontsize=16, color=INK)
    axes[1].set_ylabel("GB")
    for ax in axes:
        ax.set_xticks(np.arange(3), [f"{s} px\n{int(next(r for r in rows if int(r['img_size']) == s)['tokens']):,} tokens"
                                     for s in sizes])
        ax.grid(axis="y", color="#ececef")
        ax.set_axisbelow(True)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=13, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("DINOv2 ViT-B/14 training step  ·  A100-80GB (Runpod)", x=0.01, ha="left", fontsize=17, color=INK)
    fig.tight_layout()
    save(fig, out)


def fig_kd(runpod: Path, out: Path):
    rows = list(csv.DictReader((runpod / "kd_sweep_runpod/kd-validation.csv").open()))
    temps, alphas = [2.0, 4.0, 8.0], [0.5, 0.7, 0.9]
    m = np.array([[float(next(r for r in rows if float(r["temperature"]) == t and float(r["alpha"]) == a)["macro_f1_4"])
                   for a in alphas] for t in temps])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("nyu", [PALE, PURPLE])
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.imshow(m, cmap=cmap, vmin=0.95, vmax=0.98)
    # Winner = first row of kd-validation.csv (sorted by F1, then lower val loss).
    best = (temps.index(float(rows[0]["temperature"])), alphas.index(float(rows[0]["alpha"])))
    for i in range(3):
        for j in range(3):
            dark = m[i, j] > 0.965
            ax.text(j, i, f"{m[i, j]:.4f}", ha="center", va="center", fontsize=17,
                    color="white" if dark else INK, fontweight="bold" if (i, j) == best else "normal")
    ax.set_xticks(range(3), [f"α = {a}" for a in alphas])
    ax.set_yticks(range(3), [f"T = {t:g}" for t in temps])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("KD sweep: validation macro-F1 (4 classes)\nbold = selected (tie broken by lower val loss)",
                 loc="left", fontsize=16, color=INK)
    save(fig, out)


def fig_pipeline(out: Path):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(16, 6.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    top = [("1  DATA", "Carinthia SEM", "4,591 images · 6 classes\n4 px crop · seed-42 split"),
           ("2  TEACHER", "DINOv2 ViT-B/14", "fine-tune · BF16\n86 M params"),
           ("3  STUDENT", "EfficientNet-B0", "CE or KD (T, α sweep)\n4 M params"),
           ("4  COMPRESS", "BF16 · QAT W8A8", "PTQ vs QAT\nQ/DQ ONNX"),
           ("5  DEPLOY", "compile · ORT · TRT", "A100 GPU + laptop CPU"),
           ("6  MEASURE", "p50/p99 · memory", "roofline · Nsight\nbatch 1–64")]
    w, h, gap, y = 2.35, 2.5, 0.26, 3.3
    for i, (a, b, c) in enumerate(top):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc="white",
                                    ec=LIGHT, lw=2.2))
        ax.add_patch(FancyBboxPatch((x + 0.15, y + h - 0.62), w - 0.3, 0.46, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=PALE, ec="none"))
        ax.text(x + w / 2, y + h - 0.39, a, ha="center", va="center", fontsize=12, fontweight="bold", color=PURPLE)
        ax.text(x + w / 2, y + 1.3, b, ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + 0.55, c, ha="center", va="center", fontsize=10.5, color=MUTED, linespacing=1.4)
        if i < 5:
            ax.annotate("", xy=(x + w + gap - 0.02, y + h / 2), xytext=(x + w + 0.02, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
    for (cx, title, sub) in ((0.1 + 1 * (w + gap), "High-resolution training branch",
                              "224 / 518 / 1022 px · FP32 vs BF16 · standard vs FlashAttention\n+ gradient checkpointing"),
                             (0.1 + 4 * (w + gap), "Frozen held-out test + live demo",
                              "one-shot test of the frozen candidate\nlaptop CPU teacher vs student")):
        bx, bw = cx - 0.6, w + 3.6
        ax.add_patch(FancyBboxPatch((bx, 0.25), bw, 1.75, boxstyle="round,pad=0,rounding_size=0.12", fc=PALE, ec="none"))
        ax.text(bx + bw / 2, 1.42, title, ha="center", va="center", fontsize=13.5, fontweight="bold", color=PURPLE)
        ax.text(bx + bw / 2, 0.8, sub, ha="center", va="center", fontsize=10.5, color=INK, linespacing=1.4)
        ax.annotate("", xy=(cx + w / 2, 2.02), xytext=(cx + w / 2, y - 0.02),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runpod", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("docs/closeout/deck_figures"))
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    a.out.mkdir(parents=True, exist_ok=True)
    fig_throughput(repo, a.out / "deck_throughput.png")
    fig_memory(a.runpod, a.out / "deck_memory.png")
    fig_hires(a.runpod, a.out / "deck_hires.png")
    fig_kd(a.runpod, a.out / "deck_kd_sweep.png")
    fig_pipeline(a.out / "deck_pipeline.png")


if __name__ == "__main__":
    main()
