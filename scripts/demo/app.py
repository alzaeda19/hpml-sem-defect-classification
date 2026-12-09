"""Laptop CPU demo: DINOv2 teacher vs distilled EfficientNet-B0 student on a stream of SEM images.

Both models classify the same validation images one at a time on the laptop CPU. The page shows the
current image, the true class, each model's prediction and confidence, live per-model latency
(p50/p99), images per second, running macro-F1 (four populated classes and all six), agreement
between the models and the student's speedup over the teacher.

    # real run (bundle from scripts/closeout/gpu_gapfill.sh step "demo", extracted)
    PYTHONPATH=src python scripts/demo/app.py --bundle path/to/demo_bundle
    # code-path check without the bundle: random weights, synthetic images, numbers are meaningless
    PYTHONPATH=src python scripts/demo/app.py --smoke

Only validation images are used (pack_demo_images.py never reads the held-out test split).
Preprocessing matches training exactly: grayscale, 4 px right-border crop, RGB replication,
resize to 224, ImageNet normalization (semdefect.data.build_transforms, eval mode).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from semdefect import CLASS_NAMES, NUM_CLASSES
from semdefect.common.metrics import classification_report
from semdefect.data import build_transforms

REPO = Path(__file__).resolve().parents[2]
CROP_RIGHT_PX = 4
IMG = 224
CLASS_TEXT = {
    "c1": "c1 - defect type 1",
    "c2": "c2 - defect type 2 (rare: 8 images in the whole dataset)",
    "c3": "c3 - defect type 3 (majority class, about 87% of images)",
    "c4": "c4 - defect type 4",
    "c5": "c5 - defect type 5 (rare: 4 images in the whole dataset)",
    "c6_no_defect": "c6 - no defect (tool misalignment image)",
}

EXPLAINER = """
### What this demo shows
**SEM defect classification.** Fabs image suspected wafer defects with a scanning electron microscope (SEM).
Each image must be sorted into a defect class so engineers can act on it. This demo uses the public
Carinthia dataset (Infineon / KAI, Zenodo 10715190, CC BY 4.0): 4,591 grayscale 480x480 images in six classes.

**Classes.** c1, c2, c3, c4, c5 are defect types; c6 is "no defect". Classes are very uneven: c3 is about
87% of the data, c2 and c5 have only 8 and 4 images. The main metric is therefore macro-F1 over the four
populated classes (c1, c3, c4, c6); six-class macro-F1 is shown too.

**Why a small student.** The teacher is a DINOv2 ViT-B/14 vision transformer (about 86 M parameters,
about 44 GFLOPs per image). The student is an EfficientNet-B0 (about 4 M parameters, about 0.8 GFLOPs)
trained from the same labels. On the A100 study the student matched the teacher's quality within one
macro-F1 point while running about 11x faster at batch 64. Here both run on a laptop CPU, the edge target
in our proposal, so you can see the latency gap directly.

**What is measured live.** Per-image model latency (preprocessing excluded), p50 / p99 over the images seen
so far, images per second, running macro-F1 and how often the two models agree.
"""


# ----------------------------------------------------------------------------- data
def load_image(path: Path) -> Image.Image:
    """Same steps as CarinthiaDataset.load_image: grayscale, crop the right border, replicate to RGB."""
    with Image.open(path) as im:
        im = im.convert("L")
    w, h = im.size
    im = im.crop((0, 0, w - CROP_RIGHT_PX, h))
    return im.convert("RGB")


def synthetic_images(n: int, seed: int = 0) -> list[tuple[Image.Image, int]]:
    """Grayscale noise images with a bright blob, labels spread over all six classes (smoke only)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a = rng.normal(110, 20, (480, 480)).clip(0, 255)
        cy, cx, r = rng.integers(120, 360, 2).tolist() + [int(rng.integers(10, 50))]
        yy, xx = np.ogrid[:480, :480]
        a[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = 220
        im = Image.fromarray(a.astype(np.uint8), "L").crop((0, 0, 480 - CROP_RIGHT_PX, 480)).convert("RGB")
        out.append((im, i % NUM_CLASSES))
    return out


def bundle_images(bundle: Path) -> list[tuple[Image.Image, int, str]]:
    rows = list(csv.DictReader(open(bundle / "demo_val.csv")))
    items = [(load_image(bundle / "images" / r["file_name"]), int(r["label"]) - 1, r["file_name"]) for r in rows]
    random.Random(42).shuffle(items)
    return items


# ----------------------------------------------------------------------------- models
class TorchModel:
    def __init__(self, model: torch.nn.Module, name: str, runtime: str):
        self.model, self.name, self.runtime = model.eval(), name, runtime

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> np.ndarray:
        return self.model(x).float().numpy()


class OrtModel:
    def __init__(self, onnx_path: Path, name: str, threads: int):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.name, self.runtime = name, f"ONNX Runtime {ort.__version__} CPU, {threads} threads"

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        return self.sess.run(None, {self.inp: x.numpy()})[0]


def load_models(bundle: Path | None, threads: int, student_backend: str):
    from semdefect.distill.student import build_student
    from semdefect.teacher import build_teacher
    torch.set_num_threads(threads)
    teacher = build_teacher("dinov2_vitb14", num_classes=NUM_CLASSES, pretrained=False, img_size=IMG)
    student = build_student("efficientnet_b0", num_classes=NUM_CLASSES, pretrained=False)
    if bundle is None:  # smoke: random weights
        return (TorchModel(teacher, "Teacher DINOv2 ViT-B/14", f"PyTorch {torch.__version__} CPU (random weights)"),
                TorchModel(student, "Student EfficientNet-B0", f"PyTorch {torch.__version__} CPU (random weights)"))
    from semdefect.common.checkpoint import load_state_strict
    load_state_strict(teacher, bundle / "teacher.pt")
    t = TorchModel(teacher, "Teacher DINOv2 ViT-B/14", f"PyTorch {torch.__version__} CPU, {threads} threads")
    onnx = bundle / "student_fp32.onnx"
    if student_backend in ("auto", "ort") and onnx.is_file():
        try:
            return t, OrtModel(onnx, "Student EfficientNet-B0", threads)
        except ImportError:
            if student_backend == "ort":
                raise
    load_state_strict(student, bundle / "student_ce.pt")
    return t, TorchModel(student, "Student EfficientNet-B0", f"PyTorch {torch.__version__} CPU, {threads} threads")


# ----------------------------------------------------------------------------- live stats
@dataclass
class Stats:
    lat_ms: dict = field(default_factory=lambda: {"teacher": [], "student": []})
    pred: dict = field(default_factory=lambda: {"teacher": [], "student": []})
    true: list = field(default_factory=list)

    def add(self, y, pt, ps, mt, ms):
        self.true.append(y)
        self.pred["teacher"].append(pt)
        self.pred["student"].append(ps)
        self.lat_ms["teacher"].append(mt)
        self.lat_ms["student"].append(ms)

    def summary(self) -> dict:
        out = {"n": len(self.true)}
        for k in ("teacher", "student"):
            lat = np.asarray(self.lat_ms[k])
            rep = classification_report(self.true, self.pred[k], NUM_CLASSES, CLASS_NAMES)
            out[k] = dict(p50=float(np.percentile(lat, 50)), p99=float(np.percentile(lat, 99)),
                          img_s=1e3 / float(lat.mean()), f1_4=rep.macro_f1_4, f1_6=rep.macro_f1, acc=rep.accuracy)
        out["agree"] = float(np.mean(np.asarray(self.pred["teacher"]) == np.asarray(self.pred["student"])))
        out["speedup"] = out["teacher"]["p50"] / out["student"]["p50"]
        return out


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def timed(model, x) -> tuple[np.ndarray, float]:
    t = time.perf_counter()
    logits = model(x)
    return logits, (time.perf_counter() - t) * 1e3


def stream(models, items, warmup: int = 3, delay_s: float = 0.0):
    """Yield (image, per-image dict, running summary dict) for every item. Warm-up runs are not timed."""
    teacher, student = models
    tf = build_transforms(IMG, train=False, channels=3)
    x0 = tf(items[0][0]).unsqueeze(0)
    for _ in range(warmup):
        teacher(x0)
        student(x0)
    st = Stats()
    for item in items:
        im, y = item[0], item[1]
        x = tf(im).unsqueeze(0)
        lt, mt = timed(teacher, x)
        ls, ms = timed(student, x)
        pt, ps = softmax(lt)[0], softmax(ls)[0]
        st.add(y, int(pt.argmax()), int(ps.argmax()), mt, ms)
        cur = dict(file=item[2] if len(item) > 2 else "synthetic", true=CLASS_NAMES[y],
                   teacher=(CLASS_NAMES[int(pt.argmax())], float(pt.max()), mt),
                   student=(CLASS_NAMES[int(ps.argmax())], float(ps.max()), ms))
        yield im, cur, st.summary()
        if delay_s:
            time.sleep(delay_s)


# ----------------------------------------------------------------------------- UI
def fmt_current(cur: dict) -> str:
    def row(name, v):
        ok = "correct" if v[0] == cur["true"] else "WRONG"
        return f"| {name} | **{v[0]}** | {v[1]:.1%} | {v[2]:.1f} ms | {ok} |"
    return "\n".join([f"**Image:** `{cur['file']}`  \n**True class:** **{CLASS_TEXT.get(cur['true'], cur['true'])}**",
                      "", "| Model | Prediction | Confidence | Latency | |", "|---|---|---:|---:|---|",
                      row("Teacher (DINOv2)", cur["teacher"]), row("Student (EfficientNet-B0)", cur["student"])])


def fmt_summary(s: dict, runtimes: tuple[str, str]) -> str:
    t, st = s["teacher"], s["student"]
    return "\n".join([
        f"**Images processed:** {s['n']}  |  **Agreement:** {s['agree']:.1%}  |  "
        f"**Student speedup (p50):** {s['speedup']:.1f}x", "",
        "| | Teacher | Student |", "|---|---:|---:|",
        f"| Runtime | {runtimes[0]} | {runtimes[1]} |",
        f"| Latency p50 | {t['p50']:.1f} ms | {st['p50']:.1f} ms |",
        f"| Latency p99 | {t['p99']:.1f} ms | {st['p99']:.1f} ms |",
        f"| Images / s | {t['img_s']:.1f} | {st['img_s']:.1f} |",
        f"| Running macro-F1, 4 classes | {t['f1_4']:.3f} | {st['f1_4']:.3f} |",
        f"| Running macro-F1, 6 classes | {t['f1_6']:.3f} | {st['f1_6']:.3f} |",
        f"| Running accuracy | {t['acc']:.1%} | {st['acc']:.1%} |", "",
        "_Latency is model forward on this CPU at batch 1, after warm-up; image decode and preprocessing are "
        "excluded. Running F1 over a small, class-balanced validation sample is noisy and is not the "
        "held-out test result._"])


def ui_theme():
    """Light shadcn-like theme: zinc neutrals, small radii, Inter."""
    import gradio as gr
    return gr.themes.Base(primary_hue="violet", neutral_hue="zinc", radius_size="md",
                          font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
                          font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"]).set(
        body_background_fill="#fafafa", block_background_fill="#ffffff", block_border_color="#e4e4e7",
        block_shadow="0 1px 2px rgba(0,0,0,.04)", block_label_text_color="#71717a")


def build_ui(models, items, smoke: bool, delay_s: float):
    import inspect

    import gradio as gr
    import wafer_ui as W
    runtimes = (models[0].runtime, models[1].runtime)
    title = "SEM wafer-defect classification: DINOv2 teacher vs EfficientNet-B0 student"
    style = dict(theme=ui_theme(), css=W.CSS)
    in_blocks = "css" in inspect.signature(gr.Blocks.__init__).parameters  # Gradio < 6 styles Blocks, >= 6 launch()
    with gr.Blocks(title=title, **(style if in_blocks else {})) as demo:
        gr.HTML(W.header_html(runtimes, smoke))
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                with gr.Group(elem_classes="sem-card"):
                    img = gr.Image(label="SEM frame (validation split)", height=340, type="pil", elem_id="sem-image",
                                   show_label=True, interactive=False)
                    meta = gr.HTML(W.frame_meta_html(None))
                btn = gr.Button("Start inspection", elem_id="sem-run", size="lg")
                wafer = gr.HTML(W.wafer_map_html([], len(items)))
            with gr.Column(scale=7):
                kpis = gr.HTML(W.kpis_html(None))
                cards = gr.HTML(W.models_html(None, runtimes))
                stats = gr.HTML(W.stats_html(None, [], []))
                gr.HTML(W.EXPLAIN_HTML)

        def run():
            hist, lt, ls = [], [], []
            for im, c, s in stream(models, items, delay_s=delay_s):
                hist.append(dict(file=c["file"], true=c["true"], teacher=c["teacher"][0], student=c["student"][0]))
                lt.append(c["teacher"][2])
                ls.append(c["student"][2])
                yield (im, W.frame_meta_html(c), W.wafer_map_html(hist, len(items)), W.kpis_html(s),
                       W.models_html(c, runtimes), W.stats_html(s, lt, ls))
        btn.click(run, outputs=[img, meta, wafer, kpis, cards, stats])
    demo._sem_style = {} if in_blocks else style
    return demo


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bundle", type=Path, help="extracted demo_bundle directory")
    src.add_argument("--smoke", action="store_true", help="random weights + synthetic images")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--student-backend", choices=["auto", "ort", "torch"], default="auto")
    p.add_argument("--limit", type=int, default=None, help="stream at most this many images")
    p.add_argument("--delay", type=float, default=0.15, help="pause between images so the stream is watchable")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--headless-check", action="store_true",
                   help="no UI: run the stream generator once and print the final summary as JSON")
    a = p.parse_args(argv)
    models = load_models(None if a.smoke else a.bundle, a.threads, a.student_backend)
    items = synthetic_images(a.limit or 24) if a.smoke else bundle_images(a.bundle)
    if a.limit:
        items = items[: a.limit]
    if a.headless_check:
        last = None
        for _, c, s in stream(models, items):
            last = (c, s)
        print(json.dumps({"runtimes": [models[0].runtime, models[1].runtime], "last_image": last[0],
                          "summary": last[1]}, indent=2, default=str))
        return 0
    demo = build_ui(models, items, a.smoke, a.delay)
    demo.queue().launch(server_name="127.0.0.1", server_port=a.port, **demo._sem_style)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
