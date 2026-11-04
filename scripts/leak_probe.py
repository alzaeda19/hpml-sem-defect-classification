#!/usr/bin/env python3
"""Bounded CPU probe for residual right-border label leakage after the right-edge crop.

Question: once CarinthiaDataset removes the right `--crop-right-px` columns (default 4), does the
new right edge of the image still carry class information that the left edge does not? The
documented artifact is a 3 px black right border on defect classes and 2 px on class 6; JPEG
works on 8x8 blocks, so columns next to the removed border can still differ by class.

Method (deliberately simple and fast):
- Images: ONLY the requested splits from the split JSON (default train; val optional). The test
  split is refused, and no test image is ever opened.
- Features per strip, from the grayscale image scaled to [0, 1]:
    right            rightmost `--strip` columns of the CROPPED image: per-column mean and std
    left (control)   leftmost `--strip` columns: per-column mean and std
    top, bottom      first / last `--strip` rows of the CROPPED image: per-row mean and std
    right_block4     rightmost 4 columns of the CROPPED image (the JPEG block shared with the border)
    left_block4      leftmost 4 columns (control for right_block4)
    right_uncropped  rightmost `--strip` columns of the UNCROPPED image (POSITIVE CONTROL: the border
                     itself is visible here, so a working probe must detect class 6 vs rest)
- Model: StandardScaler + LogisticRegression(class_weight="balanced"), stratified K-fold
  (default 5) out-of-fold probabilities.
- Metrics: ROC AUC for class 6 (no defect) vs rest over all images, and macro one-vs-rest AUC over
  classes with >= `--min-class-images` images (multinomial model on that subset).
- Uncertainty: `--bootstrap` (default 1000) class-stratified bootstrap resamples of the out-of-fold
  predictions give a percentile 95% CI. The same resamples are reused for every strip, so the
  strip-minus-left-control difference also gets a paired 95% CI.

Interpretation rules (also written into the JSON):
- Edge strips can legitimately differ by class because image content differs by class (defect
  size, texture, framing). That is why the LEFT strip is the control: the border is on the right.
- Right strip AUC clearly above the left control (paired difference CI entirely above 0) means a
  leakage risk.
- A chance-level AUC, or a CI that includes 0.5, is "no evidence of leakage from this probe". It is
  NOT proof that there is no leakage; a deep network can find signals a linear probe on column
  statistics cannot.
- If the positive control (uncropped right strip, class 6 vs rest) is not near-perfect, the probe is
  not sensitive enough and its negative results mean little.

Usage:
    PYTHONPATH=src python3 scripts/leak_probe.py --root data_real/carinthia \\
        --split-file splits/carinthia_seed42.json --splits train --out results/.../leak_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from semdefect import CLASS_NAMES  # noqa: E402
from semdefect.data.dataset import raw_to_index, read_csv_rows  # noqa: E402

C6 = CLASS_NAMES.index("c6_no_defect")
POSITIVE_CONTROL_MIN_AUC = 0.90
STRIPS = ("right", "left", "top", "bottom", "right_block4", "left_block4", "right_uncropped")
COMPARE_TO_LEFT = {"right": "left", "top": "left", "bottom": "left", "right_block4": "left_block4",
                   "right_uncropped": "left"}
STRIP_DESCRIPTIONS = {
    "right": "rightmost {s} columns of the cropped image (per-column mean, std)",
    "left": "leftmost {s} columns (control; per-column mean, std)",
    "top": "first {s} rows of the cropped image (per-row mean, std)",
    "bottom": "last {s} rows of the cropped image (per-row mean, std)",
    "right_block4": "rightmost 4 columns of the cropped image, the JPEG 8x8 block shared with the border",
    "left_block4": "leftmost 4 columns (control for right_block4)",
    "right_uncropped": "rightmost {s} columns of the UNCROPPED image (positive control, border visible)",
}
INTERPRETATION_RULES = [
    "Edge strips can legitimately differ by class because content differs by class; the left strip is "
    "the control because the border artifact is on the right edge only.",
    "A right-strip AUC clearly above the left-control AUC (paired bootstrap difference CI entirely above 0) "
    "indicates a leakage risk.",
    "A chance-level AUC, or a 95% CI that includes 0.5, is 'no evidence of leakage from this probe', NOT "
    "proof of no leakage: a CNN or ViT may exploit signals a linear probe on column statistics cannot.",
    f"If the positive control (uncropped right strip, class 6 vs rest) has AUC below "
    f"{POSITIVE_CONTROL_MIN_AUC}, the probe is not sensitive enough and its negative results mean little.",
]


def _colstats(block: np.ndarray, axis: int) -> np.ndarray:
    return np.concatenate([block.mean(axis=axis), block.std(axis=axis)])


def strip_features(arr: np.ndarray, strip: int, crop_right_px: int) -> dict[str, np.ndarray]:
    """Features for one grayscale image `arr` [H, W] in [0, 1]."""
    h, w = arr.shape
    if crop_right_px + strip >= w or strip >= h:
        raise ValueError(f"image {w}x{h} too small for strip={strip}, crop_right_px={crop_right_px}")
    c = arr[:, : w - crop_right_px] if crop_right_px else arr
    return {
        "right": _colstats(c[:, -strip:], 0),
        "left": _colstats(c[:, :strip], 0),
        "top": _colstats(c[:strip, :], 1),
        "bottom": _colstats(c[-strip:, :], 1),
        "right_block4": _colstats(c[:, -4:], 0),
        "left_block4": _colstats(c[:, :4], 0),
        "right_uncropped": _colstats(arr[:, -strip:], 0),
    }


def load_features(root: Path, rows: list[dict], strip: int, crop_right_px: int):
    feats: dict[str, list[np.ndarray]] = {k: [] for k in STRIPS}
    sizes: Counter = Counter()
    for r in rows:
        with Image.open(root / r["image_path"]) as im:
            sizes[im.size] += 1
            arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        for k, v in strip_features(arr, strip, crop_right_px).items():
            feats[k].append(v)
    return {k: np.stack(v) for k, v in feats.items()}, sizes


def _model(seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                              random_state=seed))


def oof_scores(X: np.ndarray, y: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold probabilities [N, n_classes] (columns in sorted label order)."""
    from sklearn.model_selection import StratifiedKFold

    classes = np.unique(y)
    out = np.zeros((len(y), len(classes)), dtype=np.float64)
    for tr, te in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y):
        m = _model(seed).fit(X[tr], y[tr])
        col = {c: i for i, c in enumerate(m.classes_)}
        p = m.predict_proba(X[te])
        for j, c in enumerate(classes):
            out[te, j] = p[:, col[c]] if c in col else 0.0
    return out


def _auc_binary(y: np.ndarray, s: np.ndarray) -> float:
    """ROC AUC via the rank-sum (Mann-Whitney) identity, ties averaged; equals sklearn roc_auc_score."""
    from scipy.stats import rankdata

    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _auc_macro(y: np.ndarray, P: np.ndarray, classes: np.ndarray) -> tuple[float, dict]:
    per = {int(c): _auc_binary(y == c, P[:, j]) for j, c in enumerate(classes)}
    return float(np.mean(list(per.values()))), per


def stratified_bootstrap(y: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """`n` index resamples that keep every class's count fixed (so every AUC is defined)."""
    rng = np.random.default_rng(seed)
    by_c = [np.nonzero(y == c)[0] for c in np.unique(y)]
    return [np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in by_c]) for _ in range(n)]


def _ci(v: list[float]) -> list[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def run_probe(root: Path, csv_path: Path, split_file: Path, splits: list[str], strip: int = 16,
              crop_right_px: int = 4, folds: int = 5, n_boot: int = 1000, seed: int = 42,
              min_class_images: int = 20, max_per_class: int = 0) -> dict:
    t0 = time.time()
    if "test" in splits:
        raise ValueError("leak_probe never reads the test split; use train and optionally val")
    bad = [s for s in splits if s not in ("train", "val")]
    if bad:
        raise ValueError(f"unknown split(s) {bad}; allowed: train, val")
    with open(split_file) as f:
        split = json.load(f)
    keep = set()
    for s in splits:
        keep |= set(split[s])
    test_names = set(split.get("test", []))
    if keep & test_names:
        raise ValueError("split file lists some file names in both the requested splits and test")
    rows = [r for r in read_csv_rows(csv_path) if r["file_name"] in keep]
    if len(rows) != len(keep):
        raise ValueError(f"{len(keep) - len(rows)} requested file names are not in {csv_path}")
    assert not ({r["file_name"] for r in rows} & test_names)
    n_before = Counter(raw_to_index(r["label"]) for r in rows)
    if max_per_class:
        # deterministic subsample per class (bounded runtime); rows are sorted by file_name
        rng = np.random.default_rng(seed)
        keep_rows = []
        for c in sorted(n_before):
            rc = [r for r in rows if raw_to_index(r["label"]) == c]
            if len(rc) > max_per_class:
                rc = [rc[i] for i in sorted(rng.choice(len(rc), max_per_class, replace=False))]
            keep_rows += rc
        rows = sorted(keep_rows, key=lambda r: r["file_name"])
    y = np.array([raw_to_index(r["label"]) for r in rows])
    feats, sizes = load_features(root, rows, strip, crop_right_px)
    t_load = time.time() - t0

    counts = Counter(y.tolist())
    macro_classes = np.array(sorted(c for c, n in counts.items() if n >= min_class_images))
    msub = np.isin(y, macro_classes)
    yb = (y == C6).astype(int)
    ym = y[msub]
    boot_b = stratified_bootstrap(yb, n_boot, seed)
    boot_m = stratified_bootstrap(ym, n_boot, seed + 1)

    res: dict[str, dict] = {}
    boots: dict[str, dict[str, np.ndarray]] = {}
    for k in STRIPS:
        X = feats[k]
        sb = oof_scores(X, yb, folds, seed)[:, 1]
        Pm = oof_scores(X[msub], ym, folds, seed)
        auc_b = _auc_binary(yb, sb)
        auc_m, per = _auc_macro(ym, Pm, macro_classes)
        bb = np.array([_auc_binary(yb[ix], sb[ix]) for ix in boot_b])
        bm = np.array([_auc_macro(ym[ix], Pm[ix], macro_classes)[0] for ix in boot_m])
        boots[k] = {"b": bb, "m": bm}
        res[k] = {
            "description": STRIP_DESCRIPTIONS[k].format(s=strip),
            "n_features": int(X.shape[1]),
            "c6_vs_rest": {"auc": auc_b, "ci95": _ci(bb), "n_pos": int(yb.sum()), "n_neg": int(len(yb) - yb.sum()),
                           "ci_includes_0.5": bool(_ci(bb)[0] <= 0.5 <= _ci(bb)[1])},
            "macro_ovr": {"auc": auc_m, "ci95": _ci(bm), "classes": [CLASS_NAMES[c] for c in macro_classes],
                          "per_class_auc": {CLASS_NAMES[c]: v for c, v in per.items()},
                          "ci_includes_0.5": bool(_ci(bm)[0] <= 0.5 <= _ci(bm)[1])},
        }

    comparisons, verdicts = {}, {}
    for k, ctrl in COMPARE_TO_LEFT.items():
        comp = {"control": ctrl}
        for task in ("b", "m"):
            name = "c6_vs_rest" if task == "b" else "macro_ovr"
            d = boots[k][task] - boots[ctrl][task]
            diff = res[k][name]["auc"] - res[ctrl][name]["auc"]
            ci = _ci(list(d))
            if res[k][name]["ci_includes_0.5"]:
                v = "no evidence of leakage from this probe (AUC CI includes 0.5); not proof of no leakage"
            elif ci[0] > 0:
                v = "LEAKAGE RISK: AUC clearly above the control (paired difference CI above 0)"
            else:
                v = ("class signal present but not above the control (paired difference CI includes or is below 0); "
                     "consistent with content differences; no evidence of border-specific leakage from this probe, "
                     "not proof of no leakage")
            comp[name] = {"auc_minus_control": float(diff), "ci95": ci}
            verdicts[f"{k}:{name}"] = v
        comparisons[k] = comp

    pc = res["right_uncropped"]["c6_vs_rest"]
    sensitive = pc["auc"] >= POSITIVE_CONTROL_MIN_AUC
    positive_control = {
        "strip": "right_uncropped", "task": "c6_vs_rest", "auc": pc["auc"], "ci95": pc["ci95"],
        "threshold": POSITIVE_CONTROL_MIN_AUC, "sensitive": bool(sensitive),
        "statement": ("positive control detects the uncropped border; the probe is sensitive to a border-sized signal"
                      if sensitive else
                      "positive control is NOT near-perfect: the probe is not sensitive enough and its negative "
                      "results mean little"),
    }
    right_verdict = verdicts["right:c6_vs_rest"]
    summary = (f"right strip after {crop_right_px} px crop, class 6 vs rest: AUC {res['right']['c6_vs_rest']['auc']:.3f} "
               f"(95% CI {res['right']['c6_vs_rest']['ci95'][0]:.3f} to {res['right']['c6_vs_rest']['ci95'][1]:.3f}) "
               f"vs left control {res['left']['c6_vs_rest']['auc']:.3f}; verdict: {right_verdict}. "
               f"Positive control: {positive_control['statement']}.")
    return {
        "summary": summary,
        "interpretation_rules": INTERPRETATION_RULES,
        "positive_control": positive_control,
        "verdicts": verdicts,
        "strips": res,
        "comparisons": comparisons,
        "data": {
            "root": str(root), "csv": str(csv_path), "split_file": str(split_file), "splits_used": splits,
            "test_split_read": False, "n_images": int(len(y)),
            "max_per_class": int(max_per_class),
            "class_counts_before_subsample": {CLASS_NAMES[c]: int(n_before.get(c, 0)) for c in range(len(CLASS_NAMES))},
            "class_counts": {CLASS_NAMES[c]: int(counts.get(c, 0)) for c in range(len(CLASS_NAMES))},
            "image_sizes": {f"{w}x{h}": int(n) for (w, h), n in sorted(sizes.items())},
        },
        "params": {"strip": strip, "crop_right_px": crop_right_px, "folds": folds, "bootstrap": n_boot,
                   "bootstrap_kind": "class-stratified percentile, paired across strips", "seed": seed,
                   "min_class_images_for_macro": min_class_images,
                   "model": "StandardScaler + LogisticRegression(class_weight=balanced, max_iter=2000)",
                   "positive_control_min_auc": POSITIVE_CONTROL_MIN_AUC},
        "runtime_s": {"load": round(t_load, 1), "total": round(time.time() - t0, 1)},
    }


def print_report(rep: dict) -> None:
    d = rep["data"]
    print(f"leak probe on splits {d['splits_used']} (test split NOT read): {d['n_images']} images, "
          f"class counts {json.dumps(d['class_counts'])}, sizes {json.dumps(d['image_sizes'])}")
    print(f"{'strip':<16} {'c6 vs rest AUC [95% CI]':<30} {'macro OvR AUC [95% CI]':<30}")
    for k, r in rep["strips"].items():
        b, m = r["c6_vs_rest"], r["macro_ovr"]
        print(f"{k:<16} {b['auc']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]{'':<11}"
              f"{m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]")
    print("paired difference vs control (AUC minus control [95% CI]):")
    for k, c in rep["comparisons"].items():
        print(f"  {k} - {c['control']}: c6 {c['c6_vs_rest']['auc_minus_control']:+.3f} "
              f"[{c['c6_vs_rest']['ci95'][0]:+.3f}, {c['c6_vs_rest']['ci95'][1]:+.3f}]  macro "
              f"{c['macro_ovr']['auc_minus_control']:+.3f} [{c['macro_ovr']['ci95'][0]:+.3f}, "
              f"{c['macro_ovr']['ci95'][1]:+.3f}]")
    print("verdicts:")
    for k, v in rep["verdicts"].items():
        print(f"  {k}: {v}")
    pc = rep["positive_control"]
    print(f"positive control (uncropped right strip, c6 vs rest): AUC {pc['auc']:.3f} "
          f"[{pc['ci95'][0]:.3f}, {pc['ci95'][1]:.3f}] -> {pc['statement']}")
    print("rules:")
    for r in rep["interpretation_rules"]:
        print("  -", r)
    print("SUMMARY:", rep["summary"])
    print("runtime_s:", json.dumps(rep["runtime_s"]))


def main(argv=None) -> None:
    from semdefect.common.paths import REAL_DATA_ROOT, SPLIT_FILE, csv_for_root

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=REAL_DATA_ROOT, help="directory containing data/carinthia.csv")
    p.add_argument("--csv", default=None, help="defaults to <root>/data/carinthia.csv")
    p.add_argument("--split-file", default=SPLIT_FILE)
    p.add_argument("--splits", default="train", help="comma list from {train,val}; test is refused")
    p.add_argument("--out", required=True)
    p.add_argument("--strip", type=int, default=16)
    p.add_argument("--crop-right-px", type=int, default=4)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-class-images", type=int, default=20)
    p.add_argument("--max-per-class", type=int, default=0,
                   help="deterministic per-class subsample cap for bounded runtime (0 = no cap)")
    a = p.parse_args(argv)
    root = Path(a.root)
    csv_path = Path(a.csv) if a.csv else csv_for_root(root)
    rep = run_probe(root, csv_path, Path(a.split_file), [s.strip() for s in a.splits.split(",") if s.strip()],
                    a.strip, a.crop_right_px, a.folds, a.bootstrap, a.seed, a.min_class_images,
                    a.max_per_class)
    print_report(rep)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print("report ->", out)


if __name__ == "__main__":
    main()
