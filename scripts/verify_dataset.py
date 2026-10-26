#!/usr/bin/env python3
"""Measure the facts about the Carinthia data that the Zenodo record does not state.

Run this once after unzipping data.zip, then copy the numbers into the "Unverified" rows
of docs/DATASET_NOTES.md:

    python3 scripts/verify_dataset.py --root /path/containing/data --out results/verify_report.json

Expects `<root>/data/carinthia.csv` and `<root>/data/images/`. Prints a human summary and
writes a JSON report with keys: n_rows, class_counts, size_distribution, modes,
mean_bytes_per_file, border_width_hist, near_duplicate_pairs, near_duplicate_groups,
and the parameters used. Works on the synthetic dataset (tests/test_data_splits.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semdefect import CLASS_NAMES  # noqa: E402
from semdefect.data.dataset import raw_to_index, read_csv_rows  # noqa: E402

DEFAULT_BLACK_MAX = 16  # a column counts as black when every pixel is <= this (JPEG ringing)
HASH_SIZE = 8


def trailing_black_columns(arr: np.ndarray, black_max: int) -> int:
    """Number of rightmost columns whose pixels are all <= black_max."""
    col_max = arr.max(axis=0)
    n = 0
    for v in col_max[::-1]:
        if v <= black_max:
            n += 1
        else:
            break
    return int(n)


def dhash(im: Image.Image, hash_size: int = HASH_SIZE) -> int:
    """Difference hash: resize to (hash_size+1) x hash_size, compare horizontal neighbours.
    Returns hash_size*hash_size bits packed in an int."""
    small = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def near_duplicates(hashes: dict[str, int], max_dist: int) -> tuple[list[dict], list[list[str]]]:
    """All pairs with Hamming distance <= max_dist, and the connected groups they form.
    O(n^2) on the 64-bit hashes; fine for a few thousand images."""
    names = sorted(hashes)
    vals = np.array([hashes[n] for n in names], dtype=np.uint64)
    pairs = []
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(names)):
        if i + 1 >= len(names):
            break
        x = np.bitwise_xor(vals[i + 1:], vals[i])
        # popcount via byte view
        d = np.unpackbits(x.view(np.uint8).reshape(len(x), 8), axis=1).sum(axis=1)
        for j in np.nonzero(d <= max_dist)[0]:
            b = names[i + 1 + int(j)]
            pairs.append({"a": names[i], "b": b, "distance": int(d[j])})
            ra, rb = find(names[i]), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups = defaultdict(list)
    for n in names:
        groups[find(n)].append(n)
    groups = sorted((sorted(g) for g in groups.values() if len(g) > 1), key=lambda g: g[0])
    return pairs, groups


def verify(root: Path, black_max: int = DEFAULT_BLACK_MAX, max_hamming: int = 2,
           crop_right_px: int = 0) -> dict:
    csv_path = root / "data" / "carinthia.csv"
    rows = read_csv_rows(csv_path)
    labels = {r["file_name"]: raw_to_index(r["label"]) for r in rows}
    class_counts = Counter(labels.values())
    sizes: Counter = Counter()
    modes: Counter = Counter()
    nbytes = []
    border_hist: dict[str, Counter] = defaultdict(Counter)
    hashes: dict[str, int] = {}
    missing = []
    for r in rows:
        path = root / r["image_path"]
        if not path.exists():
            missing.append(r["file_name"])
            continue
        nbytes.append(path.stat().st_size)
        with Image.open(path) as im:
            modes[im.mode] += 1
            sizes[im.size] += 1
            gray = im.convert("L")
        arr = np.asarray(gray)
        border_hist[CLASS_NAMES[labels[r["file_name"]]]][trailing_black_columns(arr, black_max)] += 1
        if crop_right_px:
            gray = gray.crop((0, 0, gray.size[0] - crop_right_px, gray.size[1]))
        hashes[r["file_name"]] = dhash(gray)
    pairs, groups = near_duplicates(hashes, max_hamming)
    cross_class = [p for p in pairs if labels[p["a"]] != labels[p["b"]]]
    return {
        "root": str(root),
        "n_rows": len(rows),
        "n_missing_files": len(missing),
        "missing_files": missing[:50],
        "class_counts": {CLASS_NAMES[c]: int(class_counts.get(c, 0)) for c in range(len(CLASS_NAMES))},
        "size_distribution": {f"{w}x{h}": int(n) for (w, h), n in sorted(sizes.items())},
        "modes": dict(modes),
        "mean_bytes_per_file": float(np.mean(nbytes)) if nbytes else 0.0,
        "border_width_hist": {c: {str(k): int(v) for k, v in sorted(h.items())}
                              for c, h in sorted(border_hist.items())},
        "near_duplicate_pairs": pairs,
        "n_near_duplicate_pairs": len(pairs),
        "n_cross_class_near_duplicate_pairs": len(cross_class),
        "near_duplicate_groups": groups,
        "params": {"black_max": black_max, "max_hamming": max_hamming, "hash": f"dhash{HASH_SIZE}",
                   "crop_right_px_before_hash": crop_right_px},
    }


def print_summary(rep: dict) -> None:
    print(f"rows: {rep['n_rows']}  missing files: {rep['n_missing_files']}")
    print("class counts:", json.dumps(rep["class_counts"]))
    print("image sizes (WxH: count):", json.dumps(rep["size_distribution"]))
    print("modes:", json.dumps(rep["modes"]))
    print(f"mean bytes per file: {rep['mean_bytes_per_file']:.1f}")
    print("right-border width histogram (class: {width: count}):")
    for c, h in rep["border_width_hist"].items():
        print(f"  {c}: {json.dumps(h)}")
    print(f"near-duplicate pairs (dhash Hamming <= {rep['params']['max_hamming']}): "
          f"{rep['n_near_duplicate_pairs']} ({rep['n_cross_class_near_duplicate_pairs']} across classes), "
          f"groups: {len(rep['near_duplicate_groups'])}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="directory containing data/carinthia.csv and data/images/")
    p.add_argument("--out", required=True, help="path of the JSON report to write")
    p.add_argument("--black-max", type=int, default=DEFAULT_BLACK_MAX,
                   help="pixel value at or below which a column counts as black")
    p.add_argument("--max-hamming", type=int, default=2)
    p.add_argument("--crop-right-px", type=int, default=0,
                   help="crop this many right columns before hashing (0 = hash the raw image)")
    a = p.parse_args(argv)
    rep = verify(Path(a.root), a.black_max, a.max_hamming, a.crop_right_px)
    print_summary(rep)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    print("report ->", out)


if __name__ == "__main__":
    main()
