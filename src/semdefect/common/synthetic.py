"""Synthetic stand-in for the Carinthia dataset so every module can be tested on CPU
without downloading data.zip.

The synthetic set mirrors the real one's shape: grayscale JPEGs, six classes with the
real class imbalance pattern (class ids 1..6, class 2 and class 5 extremely rare,
class 6 = "no defect" majority), a `carinthia.csv` with columns
image_path, file_name, label. Image size defaults to 128 px to keep tests fast; the
real native size is NOT yet verified (see docs/DATASET_NOTES.md).
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

# Real Carinthia label ids and the documented counts for the two rare classes.
# Counts for classes 1, 3, 4, 6 are NOT published in the record text; the synthetic
# counts below only preserve the ordering (6 >> 1,3,4 >> 2 > 5) for test purposes.
CARINTHIA_LABELS = [1, 2, 3, 4, 5, 6]
SYNTHETIC_COUNTS = {1: 40, 2: 8, 3: 30, 4: 30, 5: 4, 6: 80}


def make_synthetic_carinthia(root: Path, image_size: int = 128, seed: int = 0,
                             counts: dict[int, int] | None = None) -> Path:
    """Create `root/data/images/*.jpg` and `root/data/carinthia.csv`. Returns csv path."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    counts = counts or SYNTHETIC_COUNTS
    img_dir = root / "data" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in CARINTHIA_LABELS:
        for i in range(counts.get(label, 0)):
            base = rng.normal(loc=120, scale=6, size=(image_size, image_size)).clip(0, 255)
            if label != 6:  # draw a class-dependent blob near the center, like a defect
                yy, xx = np.mgrid[:image_size, :image_size]
                cy, cx = image_size // 2 + rng.integers(-5, 6), image_size // 2 + rng.integers(-5, 6)
                radius = 3 + 2 * label
                mask = (yy - cy) ** 2 + (xx - cx) ** 2 < radius ** 2
                base[mask] = 30 + 10 * label
            # right-side black border, as documented for the real images
            border = 2 if label == 6 else 3
            base[:, -border:] = 0
            name = hashlib.md5(f"{seed}-{label}-{i}".encode()).hexdigest() + ".jpg"
            Image.fromarray(base.astype(np.uint8), mode="L").save(img_dir / name, quality=90)
            rows.append({"image_path": f"data/images/{name}", "file_name": name, "label": label})
    csv_path = root / "data" / "carinthia.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "file_name", "label"])
        w.writeheader()
        w.writerows(rows)
    return csv_path
