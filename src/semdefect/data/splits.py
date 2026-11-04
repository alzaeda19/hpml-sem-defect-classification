"""Leakage-safe, deterministic train/val/test splits for Carinthia.

Rules (docs/DATASET_NOTES.md, consequence 2 and 3):
- Splits are a pure function of (CSV rows, seed). File names are sorted before any RNG use
  and the RNG is numpy's default_rng(seed), so two machines produce byte-identical JSON.
- Classes with >= `min_stratify` images are split stratified by `val_frac` / `test_frac`.
- Rarer classes use a deterministic leave-k-out: with >= 3 images, val and test each get
  exactly one image and the rest train (4 images -> 2/1/1, 8 images -> 6/1/1); with 2 images
  one goes to train and one to val; with 1 image it goes to train only.
- If `near_duplicate_groups` is given (lists of file_names that are perceptual near-duplicates,
  from scripts/verify_dataset.py), every member of a group lands in the same split so that a
  copy of a training image never sits in val or test.

The JSON layout is the shared contract: {"train": [...], "val": [...], "test": [...],
"seed": int, "policy": str} plus "counts" per split per class and some provenance.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from semdefect import CLASS_NAMES, NUM_CLASSES

from .dataset import raw_to_index, read_csv_rows

SPLIT_NAMES = ("train", "val", "test")


def _units(file_names: list[str], labels: dict[str, int],
           near_duplicate_groups: Optional[Iterable[Iterable[str]]]) -> list[list[str]]:
    """Group file names into units that must stay together. Returns units sorted by their
    first (smallest) member so the order is deterministic."""
    known = set(file_names)
    parent: dict[str, str] = {f: f for f in file_names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if near_duplicate_groups:
        for group in near_duplicate_groups:
            members = sorted(g for g in group if g in known)
            for m in members[1:]:
                ra, rb = find(members[0]), find(m)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    buckets: dict[str, list[str]] = defaultdict(list)
    for f in file_names:
        buckets[find(f)].append(f)
    units = [sorted(v) for v in buckets.values()]
    units.sort(key=lambda u: u[0])
    return units


def _unit_label(unit: list[str], labels: dict[str, int]) -> int:
    """Majority label of a unit; ties broken by the smallest label id."""
    c = Counter(labels[f] for f in unit)
    best = max(c.values())
    return min(k for k, v in c.items() if v == best)


def _take(units: list[list[str]], want: int) -> tuple[list[list[str]], list[list[str]]]:
    """Pop units from the front until at least `want` images are collected."""
    taken, n = [], 0
    while units and n < want:
        u = units.pop(0)
        taken.append(u)
        n += len(u)
    return taken, units


def make_splits(
    csv_path: Path | str,
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_stratify: int = 20,
    out_json: Optional[Path | str] = None,
    near_duplicate_groups: Optional[Iterable[Iterable[str]]] = None,
) -> dict:
    """Build the split dict described in the module docstring and optionally write it."""
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac must be in (0, 1)")
    rows = read_csv_rows(csv_path)  # sorted by file_name
    labels = {r["file_name"]: raw_to_index(r["label"]) for r in rows}
    if len(labels) != len(rows):
        raise ValueError("duplicate file_name values in the CSV")
    file_names = sorted(labels)
    groups = [sorted(g) for g in near_duplicate_groups] if near_duplicate_groups else []
    groups.sort()
    units = _units(file_names, labels, groups)

    by_class: dict[int, list[list[str]]] = defaultdict(list)
    for u in units:
        by_class[_unit_label(u, labels)].append(u)

    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {s: [] for s in SPLIT_NAMES}
    for cls in range(NUM_CLASSES):  # fixed class order keeps RNG consumption deterministic
        cls_units = by_class.get(cls, [])
        if not cls_units:
            continue
        n_images = sum(len(u) for u in cls_units)
        order = rng.permutation(len(cls_units))
        shuffled = [cls_units[i] for i in order]
        if n_images >= min_stratify:
            n_test = max(1, int(round(n_images * test_frac)))
            n_val = max(1, int(round(n_images * val_frac)))
            test_u, rest = _take(shuffled, n_test)
            val_u, train_u = _take(rest, n_val)
        else:
            # Leave-k-out for rare classes, in sorted (not shuffled) unit order so the held-out
            # examples do not depend on the seed either.
            ordered = sorted(cls_units, key=lambda u: u[0])
            if n_images >= 3 and len(ordered) >= 3:
                val_u, test_u, train_u = [ordered[0]], [ordered[1]], ordered[2:]
            elif len(ordered) == 2:
                val_u, test_u, train_u = [ordered[1]], [], [ordered[0]]
            else:
                val_u, test_u, train_u = [], [], ordered
        for name, us in (("train", train_u), ("val", val_u), ("test", test_u)):
            out[name].extend(f for u in us for f in u)

    for s in SPLIT_NAMES:
        out[s].sort()
    assigned = Counter(f for s in SPLIT_NAMES for f in out[s])
    assert set(assigned) == set(file_names) and max(assigned.values()) == 1, "split is not a partition"

    counts = {
        s: {CLASS_NAMES[c]: sum(1 for f in out[s] if labels[f] == c) for c in range(NUM_CLASSES)}
        for s in SPLIT_NAMES
    }
    policy = (
        f"stratified(val_frac={val_frac},test_frac={test_frac}) for classes with >= {min_stratify} images; "
        f"deterministic leave-k-out for rarer classes (>=3 images: 1 val, 1 test, rest train; "
        f"2 images: 1 train, 1 val; 1 image: train only); file names sorted before numpy "
        f"default_rng(seed) permutation; near-duplicate groups ({len(groups)}) kept in one split"
    )
    result = {
        "train": out["train"],
        "val": out["val"],
        "test": out["test"],
        "seed": int(seed),
        "policy": policy,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "min_stratify": int(min_stratify),
        "counts": counts,
        "class_names": list(CLASS_NAMES),
        "n_rows": len(file_names),
        "near_duplicate_groups": groups,
        "source_csv": str(Path(csv_path).name),
    }
    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
    return result


def load_split(json_path: Path | str) -> dict:
    """Read a split JSON written by `make_splits` and sanity-check its shape."""
    with open(json_path) as f:
        d = json.load(f)
    for s in SPLIT_NAMES:
        if s not in d or not isinstance(d[s], list):
            raise ValueError(f"{json_path} has no list under key {s!r}")
    seen = Counter(f for s in SPLIT_NAMES for f in d[s])
    dup = [f for f, n in seen.items() if n > 1]
    if dup:
        raise ValueError(f"{json_path}: {len(dup)} file names appear in more than one split")
    return d


def main(argv: Optional[list[str]] = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Write a deterministic Carinthia split JSON.")
    p.add_argument("--csv", required=True, help="path to carinthia.csv")
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--min-stratify", type=int, default=20)
    p.add_argument("--near-dup-report", default=None,
                   help="JSON from scripts/verify_dataset.py; its near_duplicate_groups are honoured")
    a = p.parse_args(argv)
    groups = None
    if a.near_dup_report:
        with open(a.near_dup_report) as f:
            groups = json.load(f).get("near_duplicate_groups") or None
    d = make_splits(a.csv, seed=a.seed, val_frac=a.val_frac, test_frac=a.test_frac,
                    min_stratify=a.min_stratify, out_json=a.out, near_duplicate_groups=groups)
    print(json.dumps({s: len(d[s]) for s in SPLIT_NAMES}), "->", a.out)


if __name__ == "__main__":
    main()
