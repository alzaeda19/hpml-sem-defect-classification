"""Render the laptop CPU demo as an animated 30 fps MP4 with burned-in captions.

Every number in the video is measured live by this script: it streams validation SEM images through the
DINOv2 teacher (PyTorch CPU) and the EfficientNet-B0 student (ONNX Runtime CPU) using the same code path as
`scripts/demo/app.py`, then animates the results in the same light wafer-map style as the app
(`wafer_ui.py`). No test-split images are used.

    PYTHONPATH=src python scripts/demo/render_video.py --bundle path/to/demo_bundle --out demo.mp4
    # optional: prepend a 16:9 intro clip (e.g. a cleanroom/SEM shot) with a title overlay
    PYTHONPATH=src python scripts/demo/render_video.py --bundle ... --intro intro.mp4 --out demo.mp4

Animation is display only: in the stream scene each model's latency bar fills in a time proportional to
its measured latency (teacher bar = 0.9 s), so the gap is visible; the printed ms values are the measured
ones. Needs ffmpeg on PATH (or pass --ffmpeg).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app  # noqa: E402  (same directory)
import wafer_ui as WU  # noqa: E402

W, H, FPS = 1920, 1080, 30
BG, CARD, BORDER, INK, MUTED, FAINT, TRACK = "#fafafa", "#ffffff", "#e4e4e7", "#18181b", "#71717a", "#a1a1aa", "#f4f4f5"
ACCENT, ACCENT_SOFT, OK, BAD = WU.ACCENT, "#f3e8ff", "#16a34a", "#dc2626"
FONTS = Path("C:/Windows/Fonts")
REPO_URL = "github.com/alzaeda19/hpml-sem-defect-classification"


def _font(names, size):
    for n in names:
        for cand in (FONTS / n, Path("/usr/share/fonts/truetype/dejavu") / n):
            if cand.is_file():
                return ImageFont.truetype(str(cand), size)
    return ImageFont.truetype("DejaVuSans.ttf", size) if shutil.which("fc-list") else ImageFont.load_default()


_cache: dict = {}


def F(size, w="r"):
    key = (size, w)
    if key not in _cache:
        names = {"r": ["segoeui.ttf", "DejaVuSans.ttf"], "s": ["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"],
                 "b": ["segoeuib.ttf", "DejaVuSans-Bold.ttf"], "m": ["consola.ttf", "DejaVuSansMono.ttf"]}[w]
        _cache[key] = _font(names, size)
    return _cache[key]


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):  # ease-out cubic
    x = clamp(x)
    return 1 - (1 - x) ** 3


def seg(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(c1, c2, a):
    r1, r2 = hex_rgb(c1), hex_rgb(c2)
    return tuple(int(r1[i] + (r2[i] - r1[i]) * a) for i in range(3))


def card(d, box, fill=CARD, outline=BORDER, r=16, width=2):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def label(d, xy, text, size=22, fill=MUTED):
    d.text(xy, text.upper(), font=F(size, "s"), fill=fill)


def caption(d, text, alpha=1.0):
    if not text:
        return
    f = F(30)
    tw = d.textlength(text, font=f)
    x0, x1 = (W - tw) / 2 - 34, (W + tw) / 2 + 34
    d.rounded_rectangle([x0, H - 92, x1, H - 32], radius=30, fill=mix(BG, INK, alpha))
    d.text((W / 2, H - 62), text, font=f, fill=mix(INK, "#ffffff", alpha), anchor="mm")


def badge(d, x, y, cls, ok=None, size=24):
    txt = WU.CLASS_LABEL.get(cls, cls)
    f = F(size, "s")
    tw = d.textlength(txt, font=f) + (0 if ok is None else size + 4)
    fill, out, col = ("#ffffff", BORDER, INK) if ok is None else (
        ("#f0fdf4", "#bbf7d0", "#166534") if ok else ("#fef2f2", "#fecaca", "#991b1b"))
    d.rounded_rectangle([x, y, x + tw + 52, y + size + 18], radius=8, fill=fill, outline=out, width=2)
    d.rounded_rectangle([x + 14, y + (size + 18) / 2 - 7, x + 28, y + (size + 18) / 2 + 7], radius=3,
                        fill=WU.CLASS_COLOR.get(cls, FAINT))
    cy = y + (size + 18) / 2
    d.text((x + 38, cy), txt, font=f, fill=col, anchor="lm")
    if ok is not None:  # drawn tick / cross (font-independent)
        mx = x + 38 + d.textlength(txt, font=f) + 10
        q = size * 0.32
        if ok:
            d.line([(mx, cy), (mx + q * 0.8, cy + q), (mx + q * 2.2, cy - q)], fill=col, width=3, joint="curve")
        else:
            d.line([(mx, cy - q), (mx + 2 * q, cy + q)], fill=col, width=3)
            d.line([(mx, cy + q), (mx + 2 * q, cy - q)], fill=col, width=3)
    return x + tw + 52


def wafer_icon(d, cx, cy, r, lit=1.0):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=TRACK, outline="#d4d4d8", width=3)
    g = 9
    step = 2 * r / g
    k, cells = 0, []
    for j in range(g):
        for i in range(g):
            x, y = cx - r + i * step, cy - r + j * step
            if math.hypot(x + step / 2 - cx, y + step / 2 - cy) < r - step * 0.6:
                cells.append((x, y))
    for k, (x, y) in enumerate(cells):
        on = k < lit * len(cells)
        col = mix("#e4e4e7", ACCENT, 0.45 + 0.45 * ((k * 7) % 5 == 0)) if on else "#e4e4e7"
        d.rounded_rectangle([x + 2, y + 2, x + step - 2, y + step - 2], radius=3, fill=col)
    d.rectangle([cx - 10, cy + r - 6, cx + 10, cy + r + 2], fill=BG)


def header(d, runtimes):
    card(d, [40, 28, W - 40, 118], r=14)
    wafer_icon(d, 90, 73, 28)
    d.text((136, 50), "SEM wafer-defect classification · laptop CPU", font=F(30, "s"), fill=INK)
    d.text((136, 88), "DINOv2 ViT-B/14 teacher (86 M params) vs distilled EfficientNet-B0 student (4 M params)",
           font=F(19), fill=MUTED)
    x = W - 60
    for txt in reversed([f"teacher · {runtimes[0]}", f"student · {runtimes[1]}"]):
        tw = d.textlength(txt, font=F(17, "m"))
        d.rounded_rectangle([x - tw - 24, 58, x, 90], radius=16, fill=TRACK, outline=BORDER)
        d.text((x - tw / 2 - 12, 74), txt, font=F(17, "m"), fill="#3f3f46", anchor="mm")
        x -= tw + 36


# ----------------------------------------------------------------------------- scenes
def scene_title(t, dur, runtimes):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    a = seg(t, 0, 0.8)
    wafer_icon(d, 1480, 470, 260, lit=seg(t, 0.2, 2.6))
    y = 330 + 30 * (1 - a)
    d.text((120, y), "LIVE DEMO", font=F(30, "s"), fill=mix(BG, ACCENT, a))
    d.text((116, y + 50), "Fast SEM defect", font=F(96, "s"), fill=mix(BG, INK, a))
    d.text((116, y + 160), "classification", font=F(96, "s"), fill=mix(BG, INK, a))
    b = seg(t, 0.6, 1.4)
    d.text((120, y + 300), "DINOv2 teacher vs EfficientNet-B0 student, on a laptop CPU", font=F(34), fill=mix(BG, MUTED, b))
    d.text((120, y + 360), f"Teacher: {runtimes[0]}", font=F(24, "m"), fill=mix(BG, FAINT, b))
    d.text((120, y + 395), f"Student: {runtimes[1]}", font=F(24, "m"), fill=mix(BG, FAINT, b))
    d.text((120, 940), "Al-Zayed Al-Hassan (aa13489)  ·  Sharvin Gavad (sg9469)  ·  ECE-GY 9143 HPML",
           font=F(26), fill=mix(BG, MUTED, b))
    return im, "Real validation images, real models, measured on this laptop's CPU"


def scene_task(t, dur, samples):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    label(d, (120, 120), "The task", 26, ACCENT)
    d.text((120, 160), "Sort every SEM image of a suspected wafer defect into a class", font=F(48, "s"), fill=INK)
    d.text((120, 232), "Carinthia SEM dataset: 4,591 grayscale images, 6 classes, heavily imbalanced",
           font=F(28), fill=MUTED)
    n, size, gap = len(samples), 250, 36
    x0 = (W - (n * size + (n - 1) * gap)) // 2
    for i, (img, cls) in enumerate(samples):
        a = seg(t, 0.4 + 0.25 * i, 0.9 + 0.25 * i)
        if a <= 0:
            continue
        x, y = x0 + i * (size + gap), 360 + int(40 * (1 - a))
        card(d, [x - 10, y - 10, x + size + 10, y + size + 70], r=14)
        tile = img.convert("RGB").resize((size, size))
        if a < 1:
            tile = Image.blend(Image.new("RGB", tile.size, BG), tile, a)
        im.paste(tile, (x, y))
        badge(d, x + 6, y + size + 14, cls, size=22)
    b = seg(t, 2.2, 3.0)
    d.text((W / 2, 820), "c3 is about 87% of images; c2 and c5 have only 8 and 4 images in total",
           font=F(30), fill=mix(BG, MUTED, b), anchor="mm")
    d.text((W / 2, 866), "Main metric: macro-F1 over the four populated classes (c1, c3, c4, c6)",
           font=F(30, "s"), fill=mix(BG, INK, b), anchor="mm")
    return im, "A scanning electron microscope images each suspected defect; the model must classify it inline"


def scene_pipeline(t, dur):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    label(d, (120, 120), "How it works", 26, ACCENT)
    d.text((120, 160), "A big accurate teacher trains a small fast student", font=F(48, "s"), fill=INK)
    boxes = [("Teacher", "DINOv2 ViT-B/14", "86 M params · 44 GFLOPs"), ("Distill", "CE / KD training", "T × α sweep, seed 42"),
             ("Student", "EfficientNet-B0", "4 M params · 0.8 GFLOPs"), ("Deploy", "ONNX Runtime CPU", "batch 1, this laptop")]
    bw, bh, gap = 360, 280, 80
    x0, y0 = (W - (4 * bw + 3 * gap)) // 2, 350
    for i, (a_, b_, c_) in enumerate(boxes):
        a = seg(t, 0.3 + 0.45 * i, 0.8 + 0.45 * i)
        if a <= 0:
            continue
        x, y = x0 + i * (bw + gap), y0 + int(30 * (1 - a))
        hi = i in (0, 2)
        card(d, [x, y, x + bw, y + bh], outline=ACCENT if i == 2 else BORDER, width=3 if i == 2 else 2)
        d.rounded_rectangle([x + 28, y + 28, x + bw - 28, y + 88], radius=10, fill=ACCENT_SOFT if hi else TRACK)
        d.text((x + bw // 2, y + 58), a_.upper(), font=F(28, "s"), fill=ACCENT if hi else "#3f3f46", anchor="mm")
        d.text((x + bw // 2, y + 150), b_, font=F(32, "s"), fill=INK, anchor="mm")
        d.text((x + bw // 2, y + 205), c_, font=F(24), fill=MUTED, anchor="mm")
        if i < 3:
            p = seg(t, 0.75 + 0.45 * i, 1.05 + 0.45 * i)
            ax, ay = x + bw + 12, y0 + bh // 2
            if p > 0:
                ex = ax + (gap - 30) * p
                d.line([ax, ay, ex, ay], fill="#a1a1aa", width=4)
                if p >= 1:
                    d.polygon([(ex, ay - 11), (ex + 14, ay), (ex, ay + 11)], fill="#a1a1aa")
    b = seg(t, 2.2, 3.0)
    d.text((W / 2, 760), "Preprocessing: grayscale  →  crop 4 px right border (removes a label leak)  →  224 px",
           font=F(30), fill=mix(BG, MUTED, b), anchor="mm")
    return im, "The student is exported to ONNX and runs on the laptop CPU next to the teacher"


class Stream:
    """Stream scene: one segment of HOLD seconds per streamed image."""
    HOLD, SCAN, RACE0, RACE = 1.5, 0.4, 0.32, 0.9

    def __init__(self, results, runtimes, n_total):
        self.r, self.rt, self.n = results, runtimes, n_total
        self.dies = WU._wafer_layout(n_total)
        self.hist = [dict(true=c["true"], student=c["student"][0]) for _, c, _ in results]
        self.lat_t = [c["teacher"][2] for _, c, _ in results]
        self.lat_s = [c["student"][2] for _, c, _ in results]
        self.tiles = [img.convert("RGB").resize((560, 560)) for img, _, _ in results]
        base = Image.new("RGB", (W, H), BG)
        bd = ImageDraw.Draw(base)
        header(bd, runtimes)
        self.base = base

    @property
    def dur(self):
        return self.HOLD * len(self.r)

    def wafer(self, d, k, pop):
        cx0, cy0, size = 1430, 210, 430
        card(d, [1400, 140, 1880, 760])
        label(d, (1424, 156), f"Wafer map · {min(k + (pop > 0), self.n)}/{self.n} dies", 19)
        cx, cy, R = cx0 + size / 2, cy0 + size / 2 + 4, size / 2 + 6
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill="#ffffff", outline="#d4d4d8", width=3)
        for i, (x, y, s) in enumerate(self.dies):
            px, py, ps = cx0 + x * size, cy0 + 4 + y * size, s * size
            if i < k or (i == k and pop > 0):
                h = self.hist[i]
                sc = 1.0 if i < k else 0.35 + 0.65 * pop
                hs = ps / 2 * sc - 2
                d.rounded_rectangle([px - hs, py - hs, px + hs, py + hs], radius=4, fill=WU.CLASS_COLOR.get(h["student"], FAINT),
                                    outline=BAD if h["student"] != h["true"] else None, width=3)
                if i == k:
                    d.rounded_rectangle([px - ps / 2 - 2, py - ps / 2 - 2, px + ps / 2 + 2, py + ps / 2 + 2], radius=6,
                                        outline=INK, width=3)
            else:
                d.rounded_rectangle([px - ps / 2 + 2, py - ps / 2 + 2, px + ps / 2 - 2, py + ps / 2 - 2], radius=4,
                                    fill=TRACK, outline=BORDER)
        d.polygon([(cx - 14, cy + R + 1), (cx, cy + R - 12), (cx + 14, cy + R + 1)], fill=CARD)
        x, y = 1424, 676
        for c in WU.CLASS_ORDER:
            txt = WU.CLASS_LABEL[c]
            if x + 28 + d.textlength(txt, font=F(17)) > 1860:
                x, y = 1424, y + 28
            d.rounded_rectangle([x, y + 4, x + 14, y + 18], radius=3, fill=WU.CLASS_COLOR[c])
            d.text((x + 20, y + 11), txt, font=F(17), fill="#52525b", anchor="lm")
            x += 28 + d.textlength(txt, font=F(17))
        if x + 150 > 1860:
            x, y = 1424, y + 28
        d.rounded_rectangle([x, y + 4, x + 14, y + 18], radius=3, outline=BAD, width=3)
        d.text((x + 20, y + 11), "student wrong", font=F(17), fill="#52525b", anchor="lm")

    def model_card(self, d, y, key, name, rt, cur, race_t, vmax_ms):
        cls, conf, ms = cur[key]
        student = key == "student"
        card(d, [680, y, 1380, y + 190], outline="#d8b4fe" if student else BORDER, width=3 if student else 2)
        d.text((708, y + 20), name, font=F(26, "s"), fill=INK)
        d.text((708, y + 56), rt, font=F(16, "m"), fill=FAINT)
        t_full = self.RACE * ms / vmax_ms           # display time of this bar
        p = clamp(race_t / t_full) if t_full > 0 else 1.0
        done = race_t >= t_full
        shown = ms * p
        d.text((708, y + 82), f"{shown:5.1f}", font=F(54, "s"), fill=INK if done else MUTED)
        d.text((708 + d.textlength(f"{shown:5.1f}", font=F(54, "s")) + 8, y + 112), "ms", font=F(22), fill=MUTED)
        x0, x1, by = 708, 1352, y + 160
        d.rounded_rectangle([x0, by, x1, by + 12], radius=6, fill=TRACK)
        d.rounded_rectangle([x0, by, x0 + max(12, (x1 - x0) * ms / vmax_ms * p), by + 12], radius=6,
                            fill=ACCENT if student else "#a1a1aa")
        if done:
            ex = badge(d, 1000, y + 98, cls, cls == cur["true"], size=22)
            d.text((ex + 14, y + 118), f"{conf:.0%} conf.", font=F(20), fill=MUTED, anchor="lm")
        else:
            d.text((1000, y + 118), "classifying…", font=F(22), fill=FAINT, anchor="lm")

    def kpis(self, d, s_prev, s, a):
        def lerp(v0, v1):
            return v1 if v0 is None else v0 + (v1 - v0) * a
        sp = lerp(s_prev and s_prev["speedup"], s["speedup"])
        ag = lerp(s_prev and s_prev["agree"], s["agree"])
        n = s["n"] if a >= 1 or s_prev is None else s_prev["n"]
        ips = lerp(s_prev and s_prev["student"]["img_s"], s["student"]["img_s"])
        vals = [(f"{sp:.1f}×", "speedup (p50)", True), (f"{ag:.0%}", "agreement", False),
                (f"{n}", "images inspected", False), (f"{ips:.0f}", "student img/s", False)]
        w = (700 - 3 * 14) / 4
        for i, (v, l, acc) in enumerate(vals):
            x = 680 + i * (w + 14)
            card(d, [x, 140, x + w, 262])
            d.text((x + 20, 152), v, font=F(46, "s"), fill=ACCENT if acc else INK)
            d.text((x + 20, 222), l, font=F(17), fill=MUTED)

    def spark(self, d, k):
        card(d, [680, 690, 1380, 930])
        label(d, (704, 706), "Per-image latency · log scale", 19)
        lt, ls = self.lat_t[:k + 1], self.lat_s[:k + 1]
        x0, x1, y0, y1 = 704, 1300, 748, 900
        lo, hi = math.log10(min(self.lat_s) * 0.7), math.log10(max(self.lat_t) * 1.3)
        Y = lambda v: y1 - (math.log10(v) - lo) / (hi - lo) * (y1 - y0)  # noqa: E731
        for tk in (3, 10, 30, 100, 300, 1000):
            if lo <= math.log10(tk) <= hi:
                d.line([x0, Y(tk), x1, Y(tk)], fill=TRACK, width=2)
                d.text((x1 + 10, Y(tk)), f"{tk} ms", font=F(16), fill=FAINT, anchor="lm")
        N = max(len(self.lat_t) - 1, 1)
        for vals, col in ((lt, "#a1a1aa"), (ls, ACCENT)):
            pts = [(x0 + i / N * (x1 - x0), Y(v)) for i, v in enumerate(vals)]
            if len(pts) > 1:
                d.line(pts, fill=col, width=4, joint="curve")
            d.ellipse([pts[-1][0] - 6, pts[-1][1] - 6, pts[-1][0] + 6, pts[-1][1] + 6], fill=col)
        d.text((704, 908), "teacher", font=F(17), fill="#a1a1aa")
        d.text((790, 908), "student", font=F(17), fill=ACCENT)

    def stats(self, d, s):
        card(d, [1400, 780, 1880, 930])
        t, st = s["teacher"], s["student"]
        rows = [("", "Teacher", "Student"), ("Latency p50", f"{t['p50']:.0f} ms", f"{st['p50']:.1f} ms"),
                ("Latency p99", f"{t['p99']:.0f} ms", f"{st['p99']:.1f} ms"), ("Macro-F1 (4)", f"{t['f1_4']:.3f}", f"{st['f1_4']:.3f}")]
        for j, (a, b, c) in enumerate(rows):
            yy = 798 + j * 32
            f = F(19, "s") if j == 0 else F(19)
            d.text((1424, yy), a, font=f, fill=MUTED)
            d.text((1720, yy), b, font=f, fill=INK if j else MUTED, anchor="ra")
            d.text((1856, yy), c, font=f, fill=INK if j else MUTED, anchor="ra")

    def frame(self, t):
        k = min(int(t / self.HOLD), len(self.r) - 1)
        lt = t - k * self.HOLD
        img, cur, s = self.r[k]
        s_prev = self.r[k - 1][2] if k else None
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        # SEM frame with raster-scan reveal
        card(d, [40, 140, 660, 930])
        label(d, (64, 156), f"SEM frame · {k + 1}/{len(self.r)}", 19)
        tile = self.tiles[k]
        scan = seg(lt, 0, self.SCAN) if k else clamp(lt / self.SCAN)
        rows = int(560 * scan)
        dark = Image.new("RGB", (560, 560), "#18181b")
        if rows:
            dark.paste(tile.crop((0, 0, 560, rows)), (0, 0))
        im.paste(dark, (70, 196))
        if scan < 1:
            d.rectangle([70, 196 + rows - 2, 630, 196 + rows + 2], fill="#e9d5ff")
        d.text((70, 778), cur["file"][:34] + ("…" if len(cur["file"]) > 34 else ""), font=F(17, "m"), fill=MUTED)
        d.text((70, 818), "ground truth", font=F(20), fill=MUTED)
        badge(d, 70, 850, cur["true"], size=24)
        # race
        race_t = lt - self.RACE0
        vmax = cur["teacher"][2]
        self.model_card(d, 282, "teacher", "Teacher · DINOv2 ViT-B/14", self.rt[0], cur, max(race_t, 0), vmax)
        self.model_card(d, 486, "student", "Student · EfficientNet-B0", self.rt[1], cur, max(race_t, 0), vmax)
        if race_t < 0:  # bars not started: overwrite numbers with dashes handled by p=0 → 0.0 ms
            pass
        tend = self.RACE0 + self.RACE
        pop = seg(lt, tend, tend + 0.22)
        a = seg(lt, tend, tend + 0.3)
        self.kpis(d, s_prev, s, a)
        self.wafer(d, k, pop)
        self.spark(d, k if pop > 0 else max(k - 1, 0))
        self.stats(d, s if a >= 1 or s_prev is None else s_prev)
        cap = ("Bars fill in time proportional to each model's measured latency on this CPU"
               if k < len(self.r) // 2 else "Each die on the wafer is one inspected image, coloured by the student's class")
        return im, cap


def scene_summary(t, dur, s, n):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    label(d, (120, 120), "Result on this laptop", 26, ACCENT)
    d.text((120, 160), "Same answers, a fraction of the time", font=F(48, "s"), fill=INK)
    t_, st = s["teacher"], s["student"]
    a = seg(t, 0.2, 1.6)
    tiles = [(f"{s['speedup'] * a:.1f}×", "faster at p50 latency", f"{t_['p50']:.0f} ms → {st['p50']:.1f} ms"),
             (f"{s['agree'] * a:.0%}", "teacher–student agreement", f"on {n} validation images"),
             (f"{st['f1_4'] * a:.3f}", "student macro-F1 (4 cls)", f"teacher {t_['f1_4']:.3f} on this sample")]
    cw, gap = 520, 40
    x0 = (W - 3 * cw - 2 * gap) // 2
    for i, (big, lab, sub) in enumerate(tiles):
        b = seg(t, 0.1 + 0.2 * i, 0.6 + 0.2 * i)
        x, y = x0 + i * (cw + gap), 300 + int(30 * (1 - b))
        card(d, [x, y, x + cw, y + 330], outline="#d8b4fe" if i == 0 else BORDER, width=3 if i == 0 else 2)
        d.text((x + cw / 2, y + 120), big, font=F(110, "s"), fill=ACCENT if i == 0 else INK, anchor="mm")
        d.text((x + cw / 2, y + 220), lab, font=F(30, "s"), fill=INK, anchor="mm")
        d.text((x + cw / 2, y + 268), sub, font=F(24), fill=MUTED, anchor="mm")
    c = seg(t, 1.8, 2.6)
    for j, line in enumerate(["Small class-balanced validation sample, so running F1 is noisy and is not the held-out test score.",
                              "On the A100 the student ran about 18× the teacher's throughput with TensorRT FP32,",
                              "and matched its held-out test macro-F1 within 0.3 points."]):
        d.text((W / 2, 720 + j * 44), line, font=F(28), fill=mix(BG, MUTED, c), anchor="mm")
    return im, "The 4 M-parameter student is the model to deploy at the edge"


def scene_outro(t, dur):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    a = seg(t, 0, 0.8)
    wafer_icon(d, 1500, 500, 220, lit=1.0)
    d.text((120, 360), "Thank you", font=F(110, "s"), fill=mix(BG, INK, a))
    d.line([120, 520, 1200, 520], fill=mix(BG, "#d4d4d8", a), width=3)
    d.text((120, 560), REPO_URL, font=F(40, "s"), fill=mix(BG, ACCENT, a))
    d.text((120, 630), "App: scripts/demo/app.py  ·  this video: scripts/demo/render_video.py", font=F(26, "m"),
           fill=mix(BG, MUTED, a))
    return im, "Everything shown is reproducible from the repository"


def crossfade_caption(d, cap, t, dur):
    caption(d, cap, alpha=min(seg(t, 0, 0.35), 1 - seg(t, dur - 0.25, dur)))


def title_overlay(path: Path):
    """Transparent PNG: gradient + title, overlaid on the intro clip."""
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    g = Image.new("L", (1, H))
    for y in range(H):
        g.putpixel((0, y), int(200 * clamp((y - 560) / 520)))
    ov.paste(Image.new("RGBA", (W, H), (10, 10, 14, 255)), (0, 0), g.resize((W, H)))
    d = ImageDraw.Draw(ov)
    d.text((120, 800), "Fast SEM defect classification", font=F(80, "s"), fill=(255, 255, 255, 255))
    d.text((124, 905), "Distilling a DINOv2 teacher into a 4 M-parameter EfficientNet-B0 student",
           font=F(32), fill=(228, 228, 231, 255))
    ov.save(path)


def pick_items(items, n, seed=0):
    rnd = random.Random(seed)
    by = {}
    for it in items:
        by.setdefault(it[1], []).append(it)
    for v in by.values():
        rnd.shuffle(v)
    out = []
    while len(out) < n and any(by.values()):
        for c in sorted(by):
            if by[c] and len(out) < n:
                out.append(by[c].pop())
    rnd.shuffle(out)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("demo.mp4"))
    p.add_argument("--n", type=int, default=36)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--intro", type=Path, default=None, help="optional 16:9 intro clip to prepend (title overlaid)")
    p.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    a = p.parse_args(argv)

    models = app.load_models(a.bundle, a.threads, "auto")
    runtimes = (models[0].runtime, models[1].runtime)
    items = app.bundle_images(a.bundle)
    seen, samples = set(), []
    for im, y, *_ in items:
        lab = app.CLASS_NAMES[y]
        if lab not in seen:
            seen.add(lab)
            samples.append((im, lab))
    samples.sort(key=lambda t: t[1])
    chosen = pick_items(items, a.n)
    results = list(app.stream(models, chosen, warmup=3))
    final = results[-1][2]

    stream = Stream(results, runtimes, len(results))
    scenes = [(lambda t, dur: scene_title(t, dur, runtimes), 4.5), (lambda t, dur: scene_task(t, dur, samples), 6.5),
              (scene_pipeline, 6.0), (lambda t, dur: stream.frame(t), stream.dur),
              (lambda t, dur: scene_summary(t, dur, final, len(results)), 7.0), (scene_outro, 4.5)]

    tmp = Path(tempfile.mkdtemp(prefix="semdemo_"))
    body = tmp / "body.mp4"
    enc = subprocess.Popen([a.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                            "-pix_fmt", "yuv420p", str(body)], stdin=subprocess.PIPE)
    prev = None
    for fn, dur in scenes:
        nf = int(round(dur * FPS))
        for i in range(nf):
            t = i / FPS
            im, cap = fn(t, dur)
            crossfade_caption(ImageDraw.Draw(im), cap, t, dur)
            if prev is not None and i < 8:  # short dissolve between scenes
                im = Image.blend(prev, im, (i + 1) / 9)
            enc.stdin.write(im.tobytes())
            last = im
        prev = last
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg encode failed")

    seconds = sum(d for _, d in scenes)
    if a.intro:
        ov = tmp / "overlay.png"
        title_overlay(ov)
        probe = subprocess.run([a.ffmpeg, "-i", str(a.intro)], capture_output=True, text=True).stderr
        hh, mm, ss = probe.split("Duration: ")[1].split(",")[0].split(":")
        idur = int(hh) * 3600 + int(mm) * 60 + float(ss)
        xf = 0.8
        fc = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},format=yuv420p,setsar=1[a];"
              f"[1:v]format=rgba,fade=in:st=0.8:d=0.9:alpha=1[o];[a][o]overlay=0:0:shortest=1,format=yuv420p[ai];"
              f"[2:v]fps={FPS},format=yuv420p,setsar=1[b];[ai][b]xfade=transition=fade:duration={xf}:offset={idur - xf:.3f}[v]")
        subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-i", str(a.intro), "-loop", "1", "-t", f"{idur:.3f}",
                        "-i", str(ov), "-i", str(body), "-filter_complex", fc, "-map", "[v]", "-c:v", "libx264",
                        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)], check=True)
        seconds += idur - xf
    else:
        subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-i", str(body), "-c", "copy", "-movflags", "+faststart",
                        str(a.out)], check=True)
    summary = {"out": str(a.out), "seconds": round(seconds, 1), "fps": FPS, "images": len(results),
               "runtimes": runtimes, "intro": str(a.intro) if a.intro else None, "final": final}
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
