#!/usr/bin/env python3
"""Render docs/midpoint_report_template.md (or --input) to a 2-page Times-Roman PDF.

Usage:
    python scripts/make_midpoint_pdf.py [--input docs/midpoint_report_template.md]
                                        [--output results/midpoint_report.pdf] [--max-pages 2]

Handles a small Markdown subset with no external Markdown library: HTML comments (dropped),
#, ##, ### headings, paragraphs, bullet lists (-, *), numbered lists (1.), pipe tables, and inline
**bold**, *italic*, `code`. Fails with a clear message when the output exceeds --max-pages.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        ListFlowable,
        ListItem,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
except ImportError:  # pragma: no cover
    sys.exit("reportlab is not installed. Run: pip install reportlab")

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO / "docs" / "midpoint_report_template.md"
DEFAULT_OUTPUT = REPO / "results" / "midpoint_report.pdf"

BODY_PT = 10.5
MARGIN = 0.8 * inch

STYLES = {
    "h1": ParagraphStyle("h1", fontName="Times-Bold", fontSize=15, leading=18, spaceAfter=4, alignment=TA_LEFT),
    "h2": ParagraphStyle("h2", fontName="Times-Bold", fontSize=12, leading=14, spaceBefore=6, spaceAfter=3),
    "h3": ParagraphStyle("h3", fontName="Times-BoldItalic", fontSize=BODY_PT, leading=BODY_PT + 2, spaceBefore=4, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=BODY_PT, leading=BODY_PT + 2.5, spaceAfter=3),
    "list": ParagraphStyle("list", fontName="Times-Roman", fontSize=BODY_PT, leading=BODY_PT + 2.5),
    "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=8.5, leading=10),
    "cell_head": ParagraphStyle("cell_head", fontName="Times-Bold", fontSize=8.5, leading=10),
}

COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
H_RE = re.compile(r"^(#{1,3})\s+(.*)$")
BULLET_RE = re.compile(r"^\s*[-*]\s+(.*)$")
NUM_RE = re.compile(r"^\s*\d+[.)]\s+(.*)$")
TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def inline(text: str) -> str:
    """Convert inline Markdown to reportlab paragraph markup, escaping XML first."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`", r'<font face="Courier" size="9">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_table_line(line: str) -> bool:
    return line.strip().startswith("|") and line.count("|") >= 2


def build_table(rows: list[list[str]], width: float) -> Table:
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]
    data = []
    for i, r in enumerate(rows):
        style = STYLES["cell_head"] if i == 0 else STYLES["cell"]
        data.append([Paragraph(inline(c), style) for c in r])
    # Weight columns by their longest cell, with a floor so narrow columns stay readable.
    weights = []
    for j in range(ncols):
        longest = max(len(r[j]) for r in rows)
        weights.append(max(9.0, min(float(longest), 32.0)))
    total = sum(weights)
    col_widths = [width * w / total for w in weights]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    return t


def parse(md: str, frame_width: float) -> list:
    md = COMMENT_RE.sub("", md)
    lines = md.splitlines()
    story: list = []
    para: list[str] = []
    list_items: list[str] = []
    list_kind: str | None = None
    table_rows: list[list[str]] = []

    def flush_para():
        if para:
            story.append(Paragraph(inline(" ".join(s.strip() for s in para)), STYLES["body"]))
            para.clear()

    def flush_list():
        nonlocal list_kind
        if list_items:
            items = [ListItem(Paragraph(inline(t), STYLES["list"]), leftIndent=12) for t in list_items]
            bullet = "1" if list_kind == "num" else "bullet"
            story.append(ListFlowable(items, bulletType=bullet, start="1" if bullet == "1" else None,
                                      leftIndent=14, bulletFontName="Times-Roman", bulletFontSize=BODY_PT,
                                      spaceAfter=3))
            list_items.clear()
        list_kind = None

    def flush_table():
        if table_rows:
            story.append(build_table(table_rows, frame_width))
            story.append(Spacer(1, 4))
            table_rows.clear()

    def flush_all():
        flush_para()
        flush_list()
        flush_table()

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            flush_all()
            continue
        if line.strip() in ("-", "*") or re.fullmatch(r"\s*\d+[.)]", line):
            continue  # a bullet whose only content was an HTML comment
        if is_table_line(line):
            flush_para()
            flush_list()
            if TABLE_SEP_RE.match(line):
                continue
            table_rows.append(split_row(line))
            continue
        flush_table()
        m = H_RE.match(line)
        if m:
            flush_all()
            level = len(m.group(1))
            story.append(Paragraph(inline(m.group(2).strip()), STYLES[f"h{level}"]))
            continue
        m = BULLET_RE.match(line)
        if m:
            flush_para()
            if list_kind not in (None, "bul"):
                flush_list()
            list_kind = "bul"
            text = m.group(1).strip()
            if text:
                list_items.append(text)
            continue
        m = NUM_RE.match(line)
        if m:
            flush_para()
            if list_kind not in (None, "num"):
                flush_list()
            list_kind = "num"
            list_items.append(m.group(1).strip())
            continue
        if list_items and raw.startswith((" ", "\t")):
            list_items[-1] += " " + line.strip()  # continuation of a wrapped list item
            continue
        flush_list()
        para.append(line)
    flush_all()
    return story


def render(md_path: Path, out_path: Path, max_pages: int) -> int:
    text = md_path.read_text(encoding="utf-8")
    if chr(0x2014) in text:
        sys.exit(f"{md_path}: contains an em dash (U+2014); the project conventions forbid it.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path), pagesize=letter,
        leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title="Midpoint Project Checkpoint", author="aa13489, sg9469",
    )
    story = parse(text, doc.width)
    if not story:
        sys.exit(f"{md_path}: nothing to render after removing comments.")
    doc.build(story)
    pages = doc.page
    if pages > max_pages:
        sys.exit(
            f"ERROR: {out_path} is {pages} pages; the checkpoint limit is {max_pages}. "
            f"Shorten {md_path} (the file was written so you can inspect the overflow)."
        )
    return pages


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--max-pages", type=int, default=2)
    args = ap.parse_args(argv)
    if not args.input.exists():
        sys.exit(f"input not found: {args.input}")
    pages = render(args.input, args.output, args.max_pages)
    print(f"wrote {args.output} ({pages} page{'s' if pages != 1 else ''}, limit {args.max_pages})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
