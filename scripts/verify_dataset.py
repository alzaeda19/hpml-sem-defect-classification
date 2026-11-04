#!/usr/bin/env python3
"""Measure the facts about the Carinthia data that the Zenodo record does not state.

Run this once after unzipping data.zip, then copy the numbers into the "Unverified" rows
of docs/DATASET_NOTES.md:

    python3 scripts/verify_dataset.py --root /path/containing/data --out results/verify_report.json

Expects `<root>/data/carinthia.csv` (comma or semicolon delimited) and `<root>/data/images/`.
Prints a human summary and writes a JSON report with keys: n_rows, class_counts,
size_distribution, modes, mean_bytes_per_file, border_width_hist, near_duplicate_pairs,
near_duplicate_groups, and the parameters used. Added keys (2026-11-03):
size_distribution_per_class, modes_per_class, mean_bytes_per_class, pair_distance_hist,
near_duplicate_group_size_counts, near_duplicate_largest_groups,
n_images_in_near_duplicate_groups, n_mixed_class_near_duplicate_groups,
near_duplicate_pairs_truncated, exact_duplicate_groups, n_exact_duplicate_groups.
`near_duplicate_pairs` lists at most `--max-pairs-in-report` pairs (smallest distance first);
`n_near_duplicate_pairs` and the groups always use every pair.

Two near-duplicate detectors are reported, and they answer different questions:
- dhash screen (existing keys near_duplicate_pairs / near_duplicate_groups / ...): an 8x8 dhash with
  Hamming <= 2. On the real archive this is NOT a valid duplicate detector: the images are
  low-texture 480x480 SEM backgrounds with a small centred defect, so the 9x8 thumbnail is dominated
  by background shading; 139,778 pairs chain into one 3,123-image group, and sampled distance-0 pairs
  show visibly different particles (docs/DATASET_NOTES.md, 2026-11-03). Kept for the record only.
- verified detector (keys verified_*; `verified_near_duplicate_groups` is what the split CLI uses by
  default): stage 1 finds candidates by whole-image high-pass correlation at 128x128 (box resize,
  minus a Gaussian blur with sigma 4, so global shading does not count), keeping pairs with
  r >= `--hp-candidate-min`; stage 2 verifies each candidate by Pearson correlation of the
  full-resolution cropped images after a light Gaussian denoise (sigma 2), keeping r >= `--verify-min-r`.
  The defaults were set on the real archive: the only visually confirmed re-capture had r 0.983, the
  next candidates (0.970 and below) were visibly different particles. Recall is not measured.

Two different views of each image are used on purpose:
- The right-border width is measured on the UNCROPPED image (that is the artifact being measured).
- Near-duplicate hashes are computed on the image AS THE MODEL SEES IT, i.e. after removing
  `--crop-right-px` columns (default 4, same as CarinthiaDataset), so that the border itself
  cannot make two images look alike or different.
Works on the synthetic dataset (tests/test_data_splits.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semdefect import CLASS_NAMES  # noqa: E402
from semdefect.data.dataset import raw_to_index, read_csv_rows  # noqa: E402

DEFAULT_BLACK_MAX = 16  # a column counts as black when every pixel is <= this (JPEG ringing)
HASH_SIZE = 8
DEFAULT_CROP_RIGHT_PX = 4  # matches CarinthiaDataset(crop_right_px=4)
N_LARGEST_GROUPS = 20
DEFAULT_MAX_PAIRS_IN_REPORT = 5000
HP_SIZE = 128            # stage 1 resolution
HP_BLUR = 4.0            # stage 1 low-frequency removal (Gaussian sigma, px at HP_SIZE)
VERIFY_BLUR = 2.0        # stage 2 denoise (Gaussian sigma, px at full resolution)
DEFAULT_HP_CANDIDATE_MIN = 0.6
DEFAULT_VERIFY_MIN_R = 0.975
DEFAULT_MAX_CANDIDATES = 5000


def _standardize(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def highpass_vector(gray: Image.Image) -> np.ndarray:
    """Stage 1 descriptor: HP_SIZE box-resized image minus its Gaussian blur, standardized."""
    s = gray.resize((HP_SIZE, HP_SIZE), Image.Resampling.BOX)
    a = np.asarray(s, np.float32) - np.asarray(s.filter(ImageFilter.GaussianBlur(HP_BLUR)), np.float32)
    return _standardize(a)


def candidate_pairs(vecs: np.ndarray, min_r: float, max_candidates: int, block: int = 512):
    """All pairs i < j with vecs[i] . vecs[j] >= min_r (blocked matmul), best first, capped."""
    out = []
    n = len(vecs)
    for s0 in range(0, n, block):
        C = vecs[s0:s0 + block] @ vecs.T
        for bi in range(C.shape[0]):
            i = s0 + bi
            js = np.nonzero(C[bi, i + 1:] >= min_r)[0] + i + 1
            out.extend((float(C[bi, j]), i, int(j)) for j in js)
    out.sort(key=lambda t: (-t[0], t[1], t[2]))
    return out[:max_candidates], len(out)


def verify_candidates(root: Path, rows: list[dict], cands, crop_right_px: int, min_r: float):
    """Stage 2: full-resolution denoised Pearson r (and mean abs difference) for each candidate."""
    from functools import lru_cache

    @lru_cache(maxsize=256)
    def load(i: int):
        with Image.open(root / rows[i]["image_path"]) as im:
            g = im.convert("L")
        if crop_right_px:
            g = g.crop((0, 0, g.size[0] - crop_right_px, g.size[1]))
        raw = np.asarray(g, np.float32)
        return _standardize(np.asarray(g.filter(ImageFilter.GaussianBlur(VERIFY_BLUR)), np.float32)), raw

    res = []
    for hp_r, i, j in sorted(cands, key=lambda t: (t[1], t[2])):
        (vi, ri), (vj, rj) = load(i), load(j)
        r = float(vi @ vj) if vi.shape == vj.shape else float("nan")
        mad = float(np.abs(ri - rj).mean()) if ri.shape == rj.shape else float("nan")
        res.append({"a": rows[i]["file_name"], "b": rows[j]["file_name"], "hp_r": round(hp_r, 4),
                    "full_r": round(r, 4), "mad": round(mad, 3), "verified": bool(r >= min_r)})
    res.sort(key=lambda d: (-d["full_r"] if d["full_r"] == d["full_r"] else 1.0, d["a"], d["b"]))
    return res


def groups_from_pairs(names: list[str], pairs: list[tuple[str, str]]) -> list[list[str]]:
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    g = defaultdict(list)
    for n in names:
        g[find(n)].append(n)
    return sorted((sorted(v) for v in g.values() if len(v) > 1), key=lambda v: v[0])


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


def near_duplicates(hashes: dict[str, int], max_dist: int,
                    n_bits: int = HASH_SIZE * HASH_SIZE) -> tuple[list[dict], list[list[str]]]:
    """All pairs with Hamming distance <= max_dist, and the connected groups they form
    (union-find over the pairs, so groups can chain: a~b and b~c puts a and c together).
    O(n^2) on the packed hashes; fine for a few thousand images."""
    names = sorted(hashes)
    n_bytes = (n_bits + 7) // 8
    vals = np.array([list(int(hashes[n]).to_bytes(n_bytes, "big")) for n in names],
                    dtype=np.uint8).reshape(len(names), n_bytes)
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
        d = np.unpackbits(x, axis=1).sum(axis=1)  # popcount per row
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


def _group_summary(groups: list[list[str]], labels: dict[str, int]) -> dict:
    """Size distribution and class composition of near-duplicate groups."""
    size_counts = Counter(len(g) for g in groups)
    largest = sorted(groups, key=lambda g: (-len(g), g[0]))[:N_LARGEST_GROUPS]
    mixed = [g for g in groups if len({labels[f] for f in g}) > 1]
    return {
        "near_duplicate_group_size_counts": {str(k): int(v) for k, v in sorted(size_counts.items())},
        "near_duplicate_largest_groups": [
            {"size": len(g), "first": g[0],
             "class_counts": {CLASS_NAMES[c]: int(n) for c, n in sorted(Counter(labels[f] for f in g).items())}}
            for g in largest
        ],
        "n_images_in_near_duplicate_groups": int(sum(len(g) for g in groups)),
        "n_mixed_class_near_duplicate_groups": len(mixed),
    }


def verify(root: Path, black_max: int = DEFAULT_BLACK_MAX, max_hamming: int = 2,
           crop_right_px: int = DEFAULT_CROP_RIGHT_PX, hash_size: int = HASH_SIZE,
           max_pairs_in_report: int = DEFAULT_MAX_PAIRS_IN_REPORT,
           hp_candidate_min: float = DEFAULT_HP_CANDIDATE_MIN, verify_min_r: float = DEFAULT_VERIFY_MIN_R,
           max_candidates: int = DEFAULT_MAX_CANDIDATES) -> dict:
    csv_path = root / "data" / "carinthia.csv"
    rows = read_csv_rows(csv_path)
    labels = {r["file_name"]: raw_to_index(r["label"]) for r in rows}
    class_counts = Counter(labels.values())
    sizes: Counter = Counter()
    modes: Counter = Counter()
    sizes_by_class: dict[str, Counter] = defaultdict(Counter)
    modes_by_class: dict[str, Counter] = defaultdict(Counter)
    bytes_by_class: dict[str, list[int]] = defaultdict(list)
    nbytes = []
    border_hist: dict[str, Counter] = defaultdict(Counter)
    hashes: dict[str, int] = {}
    hp_vecs: list[np.ndarray] = []
    hp_rows: list[dict] = []
    by_digest: dict[str, list[str]] = defaultdict(list)
    missing = []
    for r in rows:
        path = root / r["image_path"]
        cname = CLASS_NAMES[labels[r["file_name"]]]
        if not path.exists():
            missing.append(r["file_name"])
            continue
        nb = path.stat().st_size
        by_digest[hashlib.sha1(path.read_bytes()).hexdigest()].append(r["file_name"])
        nbytes.append(nb)
        bytes_by_class[cname].append(nb)
        with Image.open(path) as im:
            modes[im.mode] += 1
            sizes[im.size] += 1
            modes_by_class[cname][im.mode] += 1
            sizes_by_class[cname][im.size] += 1
            gray = im.convert("L")
        arr = np.asarray(gray)
        # border width: measured on the uncropped image
        border_hist[cname][trailing_black_columns(arr, black_max)] += 1
        # near-duplicate hash: on the image as the model sees it (right columns removed)
        if crop_right_px:
            if crop_right_px >= gray.size[0]:
                raise ValueError(f"crop_right_px={crop_right_px} is not smaller than width of {path}")
            gray = gray.crop((0, 0, gray.size[0] - crop_right_px, gray.size[1]))
        hashes[r["file_name"]] = dhash(gray, hash_size)
        hp_vecs.append(highpass_vector(gray))
        hp_rows.append(r)
    pairs, groups = near_duplicates(hashes, max_hamming, n_bits=hash_size * hash_size)
    exact = sorted(sorted(v) for v in by_digest.values() if len(v) > 1)
    # verified detector (stage 1 candidates, stage 2 full-resolution check)
    cands, n_cand_total = candidate_pairs(np.stack(hp_vecs), hp_candidate_min, max_candidates) \
        if len(hp_vecs) > 1 else ([], 0)
    checked = verify_candidates(root, hp_rows, cands, crop_right_px, verify_min_r)
    vpairs = [c for c in checked if c["verified"]]
    vgroups = groups_from_pairs([r["file_name"] for r in hp_rows], [(c["a"], c["b"]) for c in vpairs])
    full_rs = [c["full_r"] for c in checked if c["full_r"] == c["full_r"]]
    verified_block = {
        "verified_near_duplicate_pairs": vpairs,
        "n_verified_near_duplicate_pairs": len(vpairs),
        "n_cross_class_verified_pairs": sum(1 for c in vpairs if labels[c["a"]] != labels[c["b"]]),
        "verified_near_duplicate_groups": vgroups,
        "verified_group_size_counts": {str(k): int(v) for k, v in sorted(Counter(len(g) for g in vgroups).items())},
        "verified_groups_detail": [
            {"size": len(g), "members": g,
             "class_counts": {CLASS_NAMES[c]: int(n) for c, n in sorted(Counter(labels[f] for f in g).items())}}
            for g in vgroups],
        "n_hp_candidates_total": int(n_cand_total),
        "n_hp_candidates_checked": len(checked),
        "candidate_full_r_hist": {f"{lo:.2f}": int(n) for lo, n in zip(
            np.arange(-1.0, 1.0, 0.05), np.histogram(full_rs, bins=np.arange(-1.0, 1.0001, 0.05))[0]) if n},
        "top_candidates_by_full_r": [dict(c, label_a=CLASS_NAMES[labels[c["a"]]], label_b=CLASS_NAMES[labels[c["b"]]])
                                     for c in checked[:20]],
    }
    cross_class = [p for p in pairs if labels[p["a"]] != labels[p["b"]]]
    rep = {
        "root": str(root),
        "n_rows": len(rows),
        "n_missing_files": len(missing),
        "missing_files": missing[:50],
        "class_counts": {CLASS_NAMES[c]: int(class_counts.get(c, 0)) for c in range(len(CLASS_NAMES))},
        "size_distribution": {f"{w}x{h}": int(n) for (w, h), n in sorted(sizes.items())},
        "size_distribution_per_class": {c: {f"{w}x{h}": int(n) for (w, h), n in sorted(h_.items())}
                                        for c, h_ in sorted(sizes_by_class.items())},
        "modes": dict(modes),
        "modes_per_class": {c: dict(m) for c, m in sorted(modes_by_class.items())},
        "mean_bytes_per_file": float(np.mean(nbytes)) if nbytes else 0.0,
        "mean_bytes_per_class": {c: float(np.mean(v)) for c, v in sorted(bytes_by_class.items())},
        "border_width_hist": {c: {str(k): int(v) for k, v in sorted(h.items())}
                              for c, h in sorted(border_hist.items())},
        "near_duplicate_pairs": sorted(pairs, key=lambda p: (p["distance"], p["a"], p["b"]))[:max_pairs_in_report],
        "near_duplicate_pairs_truncated": len(pairs) > max_pairs_in_report,
        "n_near_duplicate_pairs": len(pairs),
        "n_cross_class_near_duplicate_pairs": len(cross_class),
        "pair_distance_hist": {str(k): int(v) for k, v in sorted(Counter(p["distance"] for p in pairs).items())},
        "near_duplicate_groups": groups,
        "exact_duplicate_groups": exact,
        "n_exact_duplicate_groups": len(exact),
        "n_cross_class_exact_duplicate_groups": sum(1 for g in exact if len({labels[f] for f in g}) > 1),
        "params": {"black_max": black_max, "max_hamming": max_hamming, "hash": f"dhash{hash_size}",
                   "max_pairs_in_report": max_pairs_in_report,
                   "crop_right_px_before_hash": crop_right_px,
                   "border_measured_on": "uncropped image",
                   "hash_computed_on": f"image with right {crop_right_px} px removed"},
    }
    rep.update(_group_summary(groups, labels))
    rep.update(verified_block)
    rep["params"].update({
        "dhash_screen_validity": "not a valid duplicate detector on the real archive; kept for the record "
                                 "(see docs/DATASET_NOTES.md 2026-11-03)",
        "verified_detector": (f"stage 1: high-pass r at {HP_SIZE}x{HP_SIZE} (box resize minus GaussianBlur({HP_BLUR})) "
                              f">= {hp_candidate_min}, at most {max_candidates} candidates; stage 2: full-resolution "
                              f"Pearson r after GaussianBlur({VERIFY_BLUR}) >= {verify_min_r}; both on the image "
                              f"with the right {crop_right_px} px removed; groups by union-find over verified pairs"),
        "hp_candidate_min": hp_candidate_min, "verify_min_r": verify_min_r, "max_candidates": max_candidates,
    })
    return rep


def print_summary(rep: dict) -> None:
    print(f"rows: {rep['n_rows']}  missing files: {rep['n_missing_files']}")
    print("class counts:", json.dumps(rep["class_counts"]))
    print("image sizes (WxH: count):", json.dumps(rep["size_distribution"]))
    print("image sizes per class:")
    for c, h in rep["size_distribution_per_class"].items():
        print(f"  {c}: {json.dumps(h)}")
    print("modes:", json.dumps(rep["modes"]), " per class:", json.dumps(rep["modes_per_class"]))
    print(f"mean bytes per file: {rep['mean_bytes_per_file']:.1f}")
    print("mean bytes per class:", json.dumps({k: round(v, 1) for k, v in rep["mean_bytes_per_class"].items()}))
    print("right-border width histogram (class: {width: count}):")
    for c, h in rep["border_width_hist"].items():
        print(f"  {c}: {json.dumps(h)}")
    print(f"near-duplicate pairs (dhash Hamming <= {rep['params']['max_hamming']}): "
          f"{rep['n_near_duplicate_pairs']} ({rep['n_cross_class_near_duplicate_pairs']} across classes), "
          f"groups: {len(rep['near_duplicate_groups'])}")
    print(f"  hashed after removing the right {rep['params']['crop_right_px_before_hash']} px; "
          f"pair distance hist: {json.dumps(rep['pair_distance_hist'])}")
    print(f"  group size counts (size: n_groups): {json.dumps(rep['near_duplicate_group_size_counts'])}; "
          f"images in groups: {rep['n_images_in_near_duplicate_groups']}; "
          f"mixed-class groups: {rep['n_mixed_class_near_duplicate_groups']}")
    print(f"exact byte-identical duplicate groups: {rep['n_exact_duplicate_groups']} "
          f"({rep['n_cross_class_exact_duplicate_groups']} across classes)")
    for g in rep["near_duplicate_largest_groups"][:5]:
        print(f"  largest: size {g['size']} first {g['first']} classes {json.dumps(g['class_counts'])}")
    print("  (the dhash screen above is kept for the record; see params.dhash_screen_validity)")
    print(f"verified detector: {rep['n_hp_candidates_total']} high-pass candidates "
          f"(r >= {rep['params']['hp_candidate_min']}), {rep['n_hp_candidates_checked']} checked at full resolution, "
          f"{rep['n_verified_near_duplicate_pairs']} verified pairs (full r >= {rep['params']['verify_min_r']}), "
          f"{rep['n_cross_class_verified_pairs']} across classes; groups: {len(rep['verified_near_duplicate_groups'])} "
          f"sizes {json.dumps(rep['verified_group_size_counts'])}")
    print("  candidate full-res r histogram (bin lower edge: count):", json.dumps(rep["candidate_full_r_hist"]))
    for c in rep["top_candidates_by_full_r"][:8]:
        print(f"  top candidate: full r {c['full_r']:.3f} hp r {c['hp_r']:.3f} mad {c['mad']:.2f} "
              f"{c['a']} ({c['label_a']}) ~ {c['b']} ({c['label_b']}) verified={c['verified']}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="directory containing data/carinthia.csv and data/images/")
    p.add_argument("--out", required=True, help="path of the JSON report to write")
    p.add_argument("--black-max", type=int, default=DEFAULT_BLACK_MAX,
                   help="pixel value at or below which a column counts as black")
    p.add_argument("--max-hamming", type=int, default=2)
    p.add_argument("--hash-size", type=int, default=HASH_SIZE,
                   help="dhash grid size (default 8 -> 64-bit hash); larger values are finer")
    p.add_argument("--max-pairs-in-report", type=int, default=DEFAULT_MAX_PAIRS_IN_REPORT,
                   help="cap on the pairs listed in the JSON (counts and groups always use all pairs)")
    p.add_argument("--hp-candidate-min", type=float, default=DEFAULT_HP_CANDIDATE_MIN,
                   help="verified detector stage 1: high-pass correlation threshold for candidates")
    p.add_argument("--verify-min-r", type=float, default=DEFAULT_VERIFY_MIN_R,
                   help="verified detector stage 2: full-resolution denoised correlation threshold")
    p.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES,
                   help="verified detector: at most this many best stage-1 candidates are checked")
    p.add_argument("--crop-right-px", type=int, default=DEFAULT_CROP_RIGHT_PX,
                   help="crop this many right columns before hashing, matching the model input "
                        "(default 4; 0 = hash the raw image). Border width is always measured uncropped.")
    a = p.parse_args(argv)
    rep = verify(Path(a.root), a.black_max, a.max_hamming, a.crop_right_px, a.hash_size,
                 a.max_pairs_in_report, a.hp_candidate_min, a.verify_min_r, a.max_candidates)
    print_summary(rep)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    print("report ->", out)


if __name__ == "__main__":
    main()
