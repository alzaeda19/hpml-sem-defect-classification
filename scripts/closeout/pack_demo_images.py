"""Copy a class-balanced sample of VALIDATION images for the laptop demo (never the held-out test split).

    python scripts/closeout/pack_demo_images.py <carinthia.csv> <data root> <split.json> <out dir>

Writes <out>/images/*.jpg and <out>/demo_val.csv (file_name,label). Every class in VAL is included;
the majority class (3) is capped at 40 images and the others at 12, so rare defects show up in the demo.
"""
import csv
import json
import random
import shutil
import sys
from pathlib import Path

from semdefect.data.dataset import read_csv_rows


def main() -> int:
    csv_path, root, split, out = sys.argv[1:5]
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    val = set(json.load(open(split))["val"])
    rows = [r for r in read_csv_rows(csv_path) if r["file_name"] in val]
    by: dict[int, list] = {}
    for r in rows:
        by.setdefault(int(r["label"]), []).append(r)
    random.seed(42)
    pick = []
    for lab, rs in sorted(by.items()):
        pick += random.sample(rs, min(len(rs), 40 if lab == 3 else 12))
    with open(out / "demo_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "label"])
        for r in pick:
            shutil.copy(Path(root) / r["image_path"], out / "images" / r["file_name"])
            w.writerow([r["file_name"], r["label"]])
    print("demo images:", len(pick), {k: min(len(v), 40 if k == 3 else 12) for k, v in sorted(by.items())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
