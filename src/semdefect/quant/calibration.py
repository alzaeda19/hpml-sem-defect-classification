"""Deterministic, class-stratified calibration set drawn from the TRAIN split only.

Both the PTQ path (fake-quant calibration, 0 training steps) and the trained QAT path start from
the SAME calibration images, so trained QAT differs from PTQ only by the fine-tuning steps.

The selection is a pure function of (split file, CSV labels, n_images, seed):
  * images come from `split_dict["train"]` only; val and test file names are rejected;
  * per-class quotas are proportional to the train class counts, with at least one image for
    every class present in train (so the rare classes 2 and 5 contribute ranges), adjusted with a
    deterministic largest-remainder rule to sum to exactly `n_images` (or the train size if smaller);
  * within a class, names are sorted and drawn with `numpy.random.default_rng(seed)`;
  * the final list is sorted, written to `<export_dir>/calibration_ids.json`, and that file's
    sha256 goes into provenance.

Images are preprocessed with the data module's eval transform (`build_transforms(img_size,
train=False)`), the same preprocessing used for evaluation and deployment.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

CALIB_IDS_FILE = "calibration_ids.json"
POLICY = ("class-stratified proportional allocation over the TRAIN split, >=1 per present class, "
          "largest remainder, numpy default_rng(seed) per class in class order, sorted output")


class CalibrationError(RuntimeError):
    pass


def allocate_per_class(counts: dict[int, int], n_images: int) -> dict[int, int]:
    """Per-class quotas summing to min(n_images, total). Deterministic."""
    counts = {int(k): int(v) for k, v in counts.items() if int(v) > 0}
    total = sum(counts.values())
    n = min(int(n_images), total)
    if n <= 0:
        return {k: 0 for k in counts}
    classes = sorted(counts)
    quota = {k: n * counts[k] / total for k in classes}
    floor_one = n >= len(classes)
    alloc = {k: min(counts[k], max(1 if floor_one else 0, int(np.floor(quota[k])))) for k in classes}
    # Too many (because of the >=1 floor): take from the largest allocations first.
    while sum(alloc.values()) > n:
        k = max((c for c in classes if alloc[c] > (1 if floor_one else 0)), key=lambda c: (alloc[c], -c))
        alloc[k] -= 1
    # Too few: give to the largest remainder among classes that still have images.
    while sum(alloc.values()) < n:
        k = max((c for c in classes if alloc[c] < counts[c]), key=lambda c: (quota[c] - alloc[c], -c))
        alloc[k] += 1
    return alloc


def select_calibration_ids(file_names: Sequence[str], labels: Sequence[int], n_images: int,
                           seed: int = 42) -> tuple[list[str], dict[int, int]]:
    """Return (sorted file names, per-class counts) for a stratified calibration subset."""
    if len(file_names) != len(labels):
        raise ValueError("file_names and labels differ in length")
    by_class: dict[int, list[str]] = {}
    for f, y in zip(file_names, labels):
        by_class.setdefault(int(y), []).append(str(f))
    alloc = allocate_per_class({k: len(v) for k, v in by_class.items()}, n_images)
    rng = np.random.default_rng(int(seed))
    chosen: list[str] = []
    for k in sorted(alloc):
        names = sorted(by_class[k])
        idx = rng.permutation(len(names))[: alloc[k]]
        chosen.extend(names[i] for i in idx)
    return sorted(chosen), {int(k): int(v) for k, v in sorted(alloc.items())}


def write_calibration_ids(csv_path: str | Path, root: str | Path, split_file: str | Path,
                          out_path: str | Path, n_images: int = 512, seed: int = 42) -> dict:
    """Select calibration ids from the train split and write them as JSON. Returns the record."""
    from semdefect.common.checkpoint import sha256_file
    from semdefect.data import CarinthiaDataset

    split_file = Path(split_file)
    if not split_file.is_file():
        raise CalibrationError(f"split file not found: {split_file}")
    split = json.loads(split_file.read_text())
    held_out = set(split.get("val", [])) | set(split.get("test", []))
    ds = CarinthiaDataset(csv_path, root, split_file=split_file, split="train")
    ids, per_class = select_calibration_ids(ds.file_names, ds.labels, n_images, seed)
    leaked = sorted(set(ids) & held_out)
    if leaked:  # only possible with a corrupt split file (a name in train AND val/test)
        raise CalibrationError(f"{len(leaked)} calibration ids are also in val/test, e.g. {leaked[:3]}")
    rec = {
        "split": "train",
        "split_file": str(split_file),
        "split_sha256": sha256_file(split_file),
        "seed": int(seed),
        "n_requested": int(n_images),
        "n_selected": len(ids),
        "n_train": len(ds),
        "train_class_counts": {str(k): v for k, v in Counter(ds.labels).items()},
        "per_class_selected": {str(k): v for k, v in per_class.items()},
        "policy": POLICY,
        "file_names": ids,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2))
    return rec


def load_calibration_ids(path: str | Path, split_file: str | Path | None = None) -> dict:
    """Read calibration_ids.json; if `split_file` is given, verify it is the split it was drawn from."""
    from semdefect.common.checkpoint import sha256_file

    path = Path(path)
    if not path.is_file():
        raise CalibrationError(f"calibration id file not found: {path}")
    rec = json.loads(path.read_text())
    if split_file is not None and rec.get("split_sha256") != sha256_file(split_file):
        raise CalibrationError(f"{path} was drawn from a different split file than {split_file} "
                               "(sha256 mismatch); delete it and re-run calib-ids")
    return rec


def ensure_calibration_ids(csv_path, root, split_file, export_dir, n_images: int = 512, seed: int = 42) -> tuple[Path, dict]:
    """Reuse <export_dir>/calibration_ids.json when it matches the split and settings, else write it."""
    path = Path(export_dir) / CALIB_IDS_FILE
    if path.is_file():
        rec = load_calibration_ids(path, split_file)
        if rec.get("seed") != int(seed) or rec.get("n_requested") != int(n_images):
            raise CalibrationError(f"{path} exists with seed={rec.get('seed')} n={rec.get('n_requested')}, "
                                   f"requested seed={seed} n={n_images}; delete it or match the settings")
        return path, rec
    return path, write_calibration_ids(csv_path, root, split_file, path, n_images, seed)


def calibration_dataset(csv_path, root, split_file, file_names: Sequence[str], img_size: int):
    """A torch Subset of the TRAIN split restricted to `file_names`, with the eval transform."""
    from torch.utils.data import Subset

    from semdefect.data import CarinthiaDataset, build_transforms

    ds = CarinthiaDataset(csv_path, root, split_file=split_file, split="train",
                          transform=build_transforms(img_size, train=False))
    pos = {f: i for i, f in enumerate(ds.file_names)}
    missing = [f for f in file_names if f not in pos]
    if missing:
        raise CalibrationError(f"{len(missing)} calibration ids are not in the train split, e.g. {missing[:3]}")
    return Subset(ds, [pos[f] for f in sorted(file_names)])
