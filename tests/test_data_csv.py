"""read_csv_rows: semicolon (real archive) and comma (synthetic) delimiters, and clear errors."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from semdefect.data import CarinthiaDataset, make_splits
from semdefect.data.dataset import detect_delimiter, read_csv_rows

ROWS = [("b.jpg", 6), ("a.jpg", 3), ("c.jpg", 1)]


def _write(tmp_path, text: str, newline: str = "\n"):
    img_dir = tmp_path / "data" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name, _ in ROWS:
        Image.fromarray(np.full((12, 10), 120, np.uint8), mode="L").save(img_dir / name)
    p = tmp_path / "data" / "carinthia.csv"
    p.write_bytes(text.replace("\n", newline).encode())
    return p


def _csv(delim: str) -> str:
    lines = [delim.join(("image_path", "file_name", "label"))]
    lines += [delim.join((f"data/images/{n}", n, str(l))) for n, l in ROWS]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("delim,newline", [(";", "\r\n"), (";", "\n"), (",", "\n"), (",", "\r\n")])
def test_both_delimiters_parse_identically(tmp_path, delim, newline):
    p = _write(tmp_path, _csv(delim), newline)
    rows = read_csv_rows(p)
    assert [r["file_name"] for r in rows] == ["a.jpg", "b.jpg", "c.jpg"]  # sorted
    assert [r["label"] for r in rows] == [3, 6, 1]
    assert rows[0]["image_path"] == "data/images/a.jpg"
    ds = CarinthiaDataset(p, tmp_path, crop_right_px=4)
    x, y = ds[0]
    assert x.shape == (3, 12, 6) and y == 2


def test_semicolon_with_bom_and_real_header(tmp_path):
    p = _write(tmp_path, "﻿" + _csv(";"), "\r\n")
    assert len(read_csv_rows(p)) == 3


def test_semicolon_csv_feeds_make_splits(tmp_path):
    p = _write(tmp_path, _csv(";"), "\r\n")
    d = make_splits(p, seed=42)
    assert sorted(d["train"] + d["val"] + d["test"]) == ["a.jpg", "b.jpg", "c.jpg"]


def test_detect_delimiter():
    assert detect_delimiter("image_path;file_name;label\r\n") == ";"
    assert detect_delimiter("image_path,file_name,label\n") == ","
    assert detect_delimiter("﻿label;image_path;file_name") == ";"


@pytest.mark.parametrize("header", ["image_path;file_name;lbl", "image_path,file_name", "path\tname\tlabel"])
def test_missing_columns_raise_clear_error(tmp_path, header):
    p = _write(tmp_path, header + "\nx;y;1\n")
    with pytest.raises(ValueError, match="required columns"):
        read_csv_rows(p)


def test_empty_csv_raises(tmp_path):
    p = _write(tmp_path, "")
    with pytest.raises(ValueError, match="empty"):
        read_csv_rows(p)


def test_non_integer_label_raises(tmp_path):
    p = _write(tmp_path, "image_path;file_name;label\ndata/images/a.jpg;a.jpg;six\n")
    with pytest.raises(ValueError, match="not an integer"):
        read_csv_rows(p)
