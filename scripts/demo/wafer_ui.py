"""Light, SEM-themed HTML views for the laptop demo (rendered into gr.HTML blocks).

Pure string builders, no Gradio import, so they are cheap to test. Styling follows a shadcn-like
system: zinc neutrals, 1 px borders, 8-12 px radii, Inter/Geist type, one accent (NYU violet) and a
fixed six-colour class palette used for the wafer map, badges and legend.
"""
from __future__ import annotations

import html
import math

ACCENT = "#57068c"
CLASS_ORDER = ["c1", "c2", "c3", "c4", "c5", "c6_no_defect"]
CLASS_LABEL = {"c1": "c1", "c2": "c2", "c3": "c3", "c4": "c4", "c5": "c5", "c6_no_defect": "c6 · no defect"}
# fixed order, never cycled; c3 (majority) is the calm teal so rare classes stand out
CLASS_COLOR = {"c1": "#e8590c", "c2": "#c2255c", "c3": "#0c8599", "c4": "#5f3dc4", "c5": "#1971c2",
               "c6_no_defect": "#868e96"}

CSS = """
:root, .gradio-container { --sem-accent: #57068c; }
.gradio-container { background: #fafafa !important; font-family: 'Inter', 'Geist', ui-sans-serif, system-ui, sans-serif !important;
  max-width: 1360px !important; }
footer { display: none !important; }
.sem-header { display:flex; align-items:center; gap:14px; padding:14px 18px; background:#fff; border:1px solid #e4e4e7;
  border-radius:12px; box-shadow:0 1px 2px rgba(0,0,0,.04); }
.sem-header h1 { font-size:18px; font-weight:600; letter-spacing:-.01em; margin:0; color:#18181b; }
.sem-header p { margin:2px 0 0; font-size:13px; color:#71717a; }
.sem-pill { margin-left:auto; display:flex; gap:6px; flex-wrap:wrap; }
.sem-pill span { font-size:12px; padding:3px 9px; border-radius:999px; border:1px solid #e4e4e7; background:#f4f4f5; color:#3f3f46;
  font-family: ui-monospace, 'JetBrains Mono', monospace; }
.sem-pill span.warn { background:#fff7ed; border-color:#fed7aa; color:#9a3412; }
.sem-card { background:#fff; border:1px solid #e4e4e7; border-radius:12px; padding:16px 18px; box-shadow:0 1px 2px rgba(0,0,0,.04); }
.sem-card h3 { margin:0 0 10px; font-size:13px; font-weight:600; color:#71717a; text-transform:uppercase; letter-spacing:.06em; }
.sem-grid2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.sem-grid4 { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
.sem-model .name { font-size:14px; font-weight:600; color:#18181b; }
.sem-model .rt { font-size:11.5px; color:#a1a1aa; font-family: ui-monospace, monospace; margin-top:2px; }
.sem-model .lat { font-size:34px; font-weight:650; letter-spacing:-.02em; color:#18181b; margin-top:10px;
  font-variant-numeric: tabular-nums; }
.sem-model .lat small { font-size:14px; font-weight:500; color:#71717a; margin-left:4px; }
.sem-model.student { border-color: #d8b4fe; box-shadow: 0 0 0 3px #f3e8ff; }
.sem-badge { display:inline-flex; align-items:center; gap:6px; font-size:12.5px; font-weight:500; padding:3px 10px;
  border-radius:6px; border:1px solid #e4e4e7; background:#fff; color:#18181b; }
.sem-badge i { width:8px; height:8px; border-radius:2px; display:inline-block; }
.sem-badge.ok { border-color:#bbf7d0; background:#f0fdf4; color:#166534; }
.sem-badge.bad { border-color:#fecaca; background:#fef2f2; color:#991b1b; }
.sem-row { display:flex; align-items:center; gap:8px; margin-top:10px; flex-wrap:wrap; }
.sem-bar { height:6px; background:#f4f4f5; border-radius:999px; overflow:hidden; margin-top:10px; }
.sem-bar > div { height:100%; border-radius:999px; }
.sem-kpi .v { font-size:28px; font-weight:650; letter-spacing:-.02em; color:#18181b; font-variant-numeric: tabular-nums; }
.sem-kpi .v.accent { color: var(--sem-accent); }
.sem-kpi .l { font-size:12.5px; color:#71717a; margin-top:2px; }
.sem-table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric: tabular-nums; }
.sem-table th { text-align:right; font-weight:500; color:#71717a; padding:6px 8px; border-bottom:1px solid #e4e4e7; }
.sem-table th:first-child, .sem-table td:first-child { text-align:left; }
.sem-table td { text-align:right; padding:6px 8px; border-bottom:1px solid #f4f4f5; color:#27272a; }
.sem-note { font-size:12px; color:#a1a1aa; margin-top:10px; line-height:1.45; }
.sem-legend { display:flex; gap:10px; flex-wrap:wrap; font-size:12px; color:#52525b; margin-top:8px; }
.sem-legend span { display:inline-flex; align-items:center; gap:5px; color:#52525b !important; }
.sem-legend i { width:10px; height:10px; border-radius:2px; display:inline-block; }
.sem-frame { position:relative; }
.sem-meta { display:flex; justify-content:space-between; align-items:center; gap:10px; font-size:12px; color:#71717a !important;
  font-family: ui-monospace, monospace; background:#fff; padding:10px 4px 2px; }
.sem-meta .file { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; min-width:0; color:#71717a !important; }
.sem-meta .gt { display:flex; align-items:center; gap:6px; white-space:nowrap; color:#71717a !important; }
.sem-card .sem-badge, .sem-meta .sem-badge { color:#18181b !important; }
.sem-card .sem-badge.ok { color:#166534 !important; } .sem-card .sem-badge.bad { color:#991b1b !important; }
.sem-note b { color:#3f3f46 !important; }
#sem-image { border-radius:10px !important; overflow:hidden; border:1px solid #e4e4e7 !important; background:#18181b !important; }
#sem-run button, button#sem-run { background:#18181b !important; color:#fff !important; border-radius:8px !important;
  border:none !important; font-weight:500 !important; }
#sem-run:hover { background:#27272a !important; }
.sem-explain { font-size:13.5px; color:#3f3f46; line-height:1.55; }
.sem-explain b { color:#18181b; }
"""


def _e(s) -> str:
    return html.escape(str(s))


def wafer_svg_icon(size: int = 34) -> str:
    """Small wafer glyph for the header: disc, notch, die grid."""
    r, c = size / 2 - 1, size / 2
    cells = []
    step = size / 7
    for i in range(7):
        for j in range(7):
            x, y = i * step, j * step
            if math.hypot(x + step / 2 - c, y + step / 2 - c) < r - step * 0.55:
                cells.append(f'<rect x="{x + .6:.1f}" y="{y + .6:.1f}" width="{step - 1.2:.1f}" height="{step - 1.2:.1f}" '
                             f'rx=".8" fill="{ACCENT}" opacity="{0.35 + 0.5 * ((i + j) % 3 == 0):.2f}"/>')
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'<circle cx="{c}" cy="{c}" r="{r}" fill="#f4f4f5" stroke="#d4d4d8"/>{"".join(cells)}'
            f'<rect x="{c - 2.5}" y="{size - 3}" width="5" height="3" fill="#fafafa"/></svg>')


def header_html(runtimes: tuple[str, str], smoke: bool) -> str:
    pills = [f"<span>teacher · {_e(runtimes[0])}</span>", f"<span>student · {_e(runtimes[1])}</span>",
             "<span>batch 1 · 224 px</span>"]
    if smoke:
        pills.append('<span class="warn">SMOKE: random weights, synthetic images</span>')
    return (f'<div class="sem-header">{wafer_svg_icon()}<div><h1>SEM wafer-defect classification · laptop CPU</h1>'
            f'<p>DINOv2 ViT-B/14 teacher (86 M params) vs distilled EfficientNet-B0 student (4 M params), '
            f'same validation images, one at a time</p></div><div class="sem-pill">{"".join(pills)}</div></div>')


def _wafer_layout(n: int) -> list[tuple[float, float, float]]:
    """Die centres (x, y) in a unit-free 0..1 box plus die size, raster order, enough for n dies."""
    g = 6
    while True:
        step = 1 / g
        dies = [((i + .5) * step, (j + .5) * step) for j in range(g) for i in range(g)
                if math.hypot((i + .5) * step - .5, (j + .5) * step - .5) <= .5 - step * .62]
        if len(dies) >= n:
            return [(x, y, step) for x, y in dies]
        g += 1


def wafer_map_html(history: list[dict], total: int) -> str:
    """Wafer map: one die per streamed image, coloured by the student's class, red ring = student wrong."""
    W = 360
    dies = _wafer_layout(max(total, 1))
    rects = []
    for k, (x, y, s) in enumerate(dies):
        px, py, ps = x * W - s * W / 2, y * W - s * W / 2, s * W
        if k < len(history):
            h = history[k]
            col = CLASS_COLOR.get(h["student"], "#adb5bd")
            stroke = ' stroke="#dc2626" stroke-width="2.2"' if h["student"] != h["true"] else ""
            op = "1" if k == len(history) - 1 else ".85"
            title = (f'{_e(h["file"])}: true {_e(h["true"])}, student {_e(h["student"])}, '
                     f'teacher {_e(h["teacher"])}')
            rects.append(f'<rect x="{px + 1.2:.1f}" y="{py + 1.2:.1f}" width="{ps - 2.4:.1f}" height="{ps - 2.4:.1f}" '
                         f'rx="2.5" fill="{col}" opacity="{op}"{stroke}><title>{title}</title></rect>')
            if k == len(history) - 1:
                rects.append(f'<rect x="{px - 1:.1f}" y="{py - 1:.1f}" width="{ps + 2:.1f}" height="{ps + 2:.1f}" rx="4" '
                             f'fill="none" stroke="#18181b" stroke-width="2"/>')
        else:
            rects.append(f'<rect x="{px + 1.2:.1f}" y="{py + 1.2:.1f}" width="{ps - 2.4:.1f}" height="{ps - 2.4:.1f}" '
                         f'rx="2.5" fill="#f4f4f5" stroke="#e4e4e7"/>')
    notch = f'<path d="M{W / 2 - 9} {W} a9 9 0 0 1 18 0 z" fill="#fafafa" stroke="#d4d4d8"/>'
    svg = (f'<svg viewBox="-6 -6 {W + 12} {W + 12}" width="100%" style="max-width:340px;display:block;margin:auto">'
           f'<circle cx="{W / 2}" cy="{W / 2}" r="{W / 2 + 2}" fill="#fff" stroke="#d4d4d8" stroke-width="1.5"/>'
           f'{"".join(rects)}{notch}</svg>')
    legend = "".join(f'<span><i style="background:{CLASS_COLOR[c]}"></i>{_e(CLASS_LABEL[c])}</span>'
                     for c in CLASS_ORDER)
    legend += '<span><i style="background:#fff;border:2px solid #dc2626"></i>student wrong</span>'
    done = len(history)
    return (f'<div class="sem-card"><h3>Wafer map · {done}/{total} dies inspected</h3>{svg}'
            f'<div class="sem-legend">{legend}</div>'
            f'<div class="sem-note">Each die is one streamed SEM image, coloured by the student\'s predicted class. '
            f'Layout is illustrative; the dataset has no wafer coordinates.</div></div>')


def _badge(cls: str, ok: bool | None = None) -> str:
    kind = "" if ok is None else (" ok" if ok else " bad")
    mark = "" if ok is None else (" ✓" if ok else " ✗")
    return (f'<span class="sem-badge{kind}"><i style="background:{CLASS_COLOR.get(cls, "#adb5bd")}"></i>'
            f'{_e(CLASS_LABEL.get(cls, cls))}{mark}</span>')


def models_html(cur: dict | None, runtimes: tuple[str, str]) -> str:
    def card(key: str, name: str, rt: str) -> str:
        extra = " student" if key == "student" else ""
        if cur is None:
            return (f'<div class="sem-card sem-model{extra}"><div class="name">{_e(name)}</div><div class="rt">{_e(rt)}</div>'
                    f'<div class="lat">-<small>ms</small></div><div class="sem-row"><span class="sem-badge">waiting</span>'
                    f'</div></div>')
        cls, conf, ms = cur[key]
        return (f'<div class="sem-card sem-model{extra}"><div class="name">{_e(name)}</div><div class="rt">{_e(rt)}</div>'
                f'<div class="lat">{ms:.1f}<small>ms</small></div>'
                f'<div class="sem-row">{_badge(cls, cls == cur["true"])}<span style="font-size:12.5px;color:#71717a">'
                f'confidence {conf:.1%}</span></div>'
                f'<div class="sem-bar"><div style="width:{conf * 100:.1f}%;background:{CLASS_COLOR.get(cls, ACCENT)}">'
                f'</div></div></div>')
    return (f'<div class="sem-grid2">{card("teacher", "Teacher · DINOv2 ViT-B/14", runtimes[0])}'
            f'{card("student", "Student · EfficientNet-B0", runtimes[1])}</div>')


def frame_meta_html(cur: dict | None) -> str:
    if cur is None:
        return '<div class="sem-meta"><span class="file">no image yet</span><span></span></div>'
    return (f'<div class="sem-meta"><span class="file" title="{_e(cur["file"])}">{_e(cur["file"])}</span>'
            f'<span class="gt">ground truth {_badge(cur["true"])}</span></div>')


def kpis_html(s: dict | None) -> str:
    if s is None:
        vals = [("-", "student speedup (p50)", True), ("-", "teacher–student agreement", False),
                ("-", "images inspected", False), ("-", "student img/s", False)]
    else:
        vals = [(f'{s["speedup"]:.1f}×', "student speedup (p50)", True),
                (f'{s["agree"]:.0%}', "teacher–student agreement", False),
                (f'{s["n"]}', "images inspected", False),
                (f'{s["student"]["img_s"]:.0f}', "student img/s", False)]
    tiles = "".join(f'<div class="sem-card sem-kpi"><div class="v{" accent" if a else ""}">{_e(v)}</div>'
                    f'<div class="l">{_e(label)}</div></div>' for v, label, a in vals)
    return f'<div class="sem-grid4">{tiles}</div>'


def latency_spark(lat_t: list[float], lat_s: list[float]) -> str:
    """Two-line latency trace, log-scaled so the 20x gap stays readable. One y-axis (ms, log)."""
    if len(lat_t) < 2:
        return ""
    W, H = 520, 120
    lo = math.log10(max(min(lat_s + lat_t) * 0.8, 0.1))
    hi = math.log10(max(lat_s + lat_t) * 1.25)
    n = len(lat_t)

    def pts(v):
        return " ".join(f'{i / (n - 1) * W:.1f},{H - (math.log10(max(x, 0.1)) - lo) / (hi - lo) * H:.1f}'
                        for i, x in enumerate(v))
    grid = "".join(
        f'<line x1="0" x2="{W}" y1="{H - (math.log10(t) - lo) / (hi - lo) * H:.1f}" '
        f'y2="{H - (math.log10(t) - lo) / (hi - lo) * H:.1f}" stroke="#f4f4f5"/>'
        f'<text x="{W + 4}" y="{H - (math.log10(t) - lo) / (hi - lo) * H + 4:.1f}" font-size="10" fill="#a1a1aa">{t:g} ms</text>'
        for t in (1, 3, 10, 30, 100, 300, 1000) if lo <= math.log10(t) <= hi)
    return (f'<svg viewBox="0 0 {W + 44} {H}" width="100%" style="margin-top:6px">{grid}'
            f'<polyline points="{pts(lat_t)}" fill="none" stroke="#a1a1aa" stroke-width="2" stroke-linejoin="round"/>'
            f'<polyline points="{pts(lat_s)}" fill="none" stroke="{ACCENT}" stroke-width="2" stroke-linejoin="round"/>'
            f'</svg><div class="sem-legend"><span><i style="background:#a1a1aa"></i>teacher</span>'
            f'<span><i style="background:{ACCENT}"></i>student</span><span>per-image latency, log scale</span></div>')


def stats_html(s: dict | None, lat_t: list[float], lat_s: list[float]) -> str:
    if s is None:
        return ('<div class="sem-card"><h3>Live statistics</h3><div class="sem-note">Press <b>Start inspection</b> to '
                'stream validation images through both models.</div></div>')
    t, st = s["teacher"], s["student"]
    rows = [("Latency p50", f'{t["p50"]:.1f} ms', f'{st["p50"]:.1f} ms'),
            ("Latency p99", f'{t["p99"]:.1f} ms', f'{st["p99"]:.1f} ms'),
            ("Images / s", f'{t["img_s"]:.1f}', f'{st["img_s"]:.1f}'),
            ("Running macro-F1 (4 cls)", f'{t["f1_4"]:.3f}', f'{st["f1_4"]:.3f}'),
            ("Running macro-F1 (6 cls)", f'{t["f1_6"]:.3f}', f'{st["f1_6"]:.3f}'),
            ("Running accuracy", f'{t["acc"]:.1%}', f'{st["acc"]:.1%}')]
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    return (f'<div class="sem-card"><h3>Live statistics</h3>{latency_spark(lat_t, lat_s)}'
            f'<table class="sem-table" style="margin-top:10px"><tr><th></th><th>Teacher</th><th>Student</th></tr>'
            f'{body}</table><div class="sem-note">Model forward at batch 1 after warm-up; decode and preprocessing '
            f'excluded. Running F1 on a small class-balanced validation sample is noisy and is not the held-out '
            f'test score.</div></div>')


EXPLAIN_HTML = """
<div class="sem-card sem-explain"><h3>About this demo</h3>
<b>Problem.</b> Fabs image suspected wafer defects with a scanning electron microscope (SEM); each image must be
sorted into a defect class inline. Data: public Carinthia set (Infineon / KAI, Zenodo 10715190, CC BY 4.0),
4,591 grayscale images, six classes (c1–c5 defects, c6 no defect), heavily imbalanced, so the main metric is
macro-F1 over the four populated classes.<br><br>
<b>Models.</b> The teacher is a DINOv2 ViT-B/14 (about 86 M parameters, 44 GFLOPs per image). The student is an
EfficientNet-B0 (about 4 M parameters, 0.8 GFLOPs). On the A100 the student reached about 18× the teacher's
throughput with TensorRT and matched its held-out test macro-F1 within 0.3 points. Here both run on a laptop
CPU, the proposal's edge target. Preprocessing matches training: grayscale, 4 px right-border crop, 224 px.
</div>
"""
