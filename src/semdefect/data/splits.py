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
  copy of a training image never sits in val or test. Groups are merged with union-find into
  "units"; a unit's class is the majority label of its members.
- Union-find chaining can produce very large units (on the real archive, dhash8 Hamming <= 2
  chains 3,123 images into one group). A unit larger than its class's val quota or test quota
  cannot be held out without breaking that quota, so it is assigned to train, a warning is
  logged, and the unit is listed under "oversize_units" in the JSON. This is deterministic and
  never raises. Val and test quotas are then filled, in the seeded shuffled order (stratified
  classes) or sorted order (rare classes), with the units that still fit; a unit that would
  overshoot the remaining quota is skipped and goes to train. If the remaining units cannot
  fill a quota, the realized count is lower and a warning is logged; "quotas" in the JSON
  records target and realized counts per class.

The JSON layout is the shared contract: {"train": [...], "val": [...], "test": [...],
"seed": int, "policy": str} plus "counts" per split per class and some provenance.
"""
from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from semdefect import CLASS_NAMES, NUM_CLASSES

from .dataset import raw_to_index, read_csv_rows

SPLIT_NAMES = ("train", "val", "test")
log = logging.getLogger(__name__)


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


def _fill(units: list[list[str]], want: int) -> tuple[list[list[str]], list[list[str]]]:
    """Walk `units` in order and take each unit that still fits into `want` images; stop once
    exactly `want` are collected. Returns (taken, rest), both in the original order. With
    singleton units this is the first `want` units, as before."""
    taken, rest, n = [], [], 0
    for u in units:
        if n < want and n + len(u) <= want:
            taken.append(u)
            n += len(u)
        else:
            rest.append(u)
    return taken, rest


def _sha256(path: Path | str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_splits(
    csv_path: Path | str,
    seed: int = 42,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_stratify: int = 20,
    out_json: Optional[Path | str] = None,
    near_duplicate_groups: Optional[Iterable[Iterable[str]]] = None,
    near_duplicate_source: Optional[str] = None,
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
    quotas: dict[str, dict] = {}
    oversize: list[dict] = []
    warnings: list[str] = []
    for cls in range(NUM_CLASSES):  # fixed class order keeps RNG consumption deterministic
        cls_units = by_class.get(cls, [])
        if not cls_units:
            continue
        n_images = sum(len(u) for u in cls_units)
        order = rng.permutation(len(cls_units))
        if n_images >= min_stratify:
            ordered = [cls_units[i] for i in order]
            want_test = max(1, int(round(n_images * test_frac)))
            want_val = max(1, int(round(n_images * val_frac)))
            mode = "stratified"
        else:
            # Leave-k-out for rare classes, in sorted (not shuffled) unit order so the held-out
            # examples do not depend on the seed either.
            ordered = sorted(cls_units, key=lambda u: u[0])
            mode = "leave-k-out"
            if n_images >= 3:
                want_val, want_test = 1, 1
            elif n_images == 2:
                want_val, want_test = 1, 0
            else:
                want_val, want_test = 0, 0
        cap = min(want_val, want_test) if want_test else want_val
        big = [u for u in ordered if len(u) > 1 and len(u) > cap]
        if big:
            for u in big:
                rec = {"class": CLASS_NAMES[cls], "size": len(u), "first": u[0],
                       "val_quota": want_val, "test_quota": want_test, "assigned": "train",
                       "member_classes": {CLASS_NAMES[c]: int(n) for c, n in
                                          sorted(Counter(labels[f] for f in u).items())}}
                oversize.append(rec)
                msg = (f"near-duplicate unit of {len(u)} images (class {CLASS_NAMES[cls]}, first {u[0]}) "
                       f"is larger than the val quota {want_val} or test quota {want_test}; assigned to train")
                warnings.append(msg)
                log.warning(msg)
            big_ids = {id(u) for u in big}
            ordered = [u for u in ordered if id(u) not in big_ids]
        if mode == "stratified":
            test_u, rest = _fill(ordered, want_test)
            val_u, train_u = _fill(rest, want_val)
        else:
            val_u, rest = _fill(ordered, want_val)
            test_u, train_u = _fill(rest, want_test)
        train_u = train_u + big
        got = {"train": sum(len(u) for u in train_u), "val": sum(len(u) for u in val_u),
               "test": sum(len(u) for u in test_u)}
        quotas[CLASS_NAMES[cls]] = {"mode": mode, "n_images": n_images, "n_units": len(cls_units),
                                    "target_val": want_val, "target_test": want_test, **got}
        for name, want in (("val", want_val), ("test", want_test)):
            if got[name] != want:
                msg = (f"class {CLASS_NAMES[cls]}: {name} has {got[name]} images, target {want} "
                       f"(near-duplicate units left too few images that fit)")
                warnings.append(msg)
                log.warning(msg)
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
        f"default_rng(seed) permutation; near-duplicate groups ({len(groups)}) kept in one split; "
        f"units larger than their class's val or test quota go to train ({len(oversize)} such units)"
    )
    unit_sizes = sorted((len(u) for u in units if len(u) > 1), reverse=True)
    mixed_units = [u for u in units if len(u) > 1 and len({labels[f] for f in u}) > 1]
    where = {f: s for s in SPLIT_NAMES for f in out[s]}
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
        "near_duplicate_source": near_duplicate_source,
        "near_duplicate_unit_sizes": unit_sizes,
        "near_duplicate_unit_size_counts": {str(k): int(v) for k, v in sorted(Counter(unit_sizes).items())},
        "n_images_in_near_duplicate_units": int(sum(unit_sizes)),
        "n_mixed_class_units": len(mixed_units),
        "n_images_placed_by_another_class": int(sum(
            sum(1 for f in u if labels[f] != _unit_label(u, labels)) for u in mixed_units)),
        "units_split_side_counts": {s: sum(1 for u in units if len(u) > 1 and where[u[0]] == s)
                                    for s in SPLIT_NAMES},
        "oversize_units": oversize,
        "quotas": quotas,
        "warnings": warnings,
        "source_csv": str(Path(csv_path).name),
        "source_csv_sha256": _sha256(csv_path),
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

    from semdefect.common.paths import SPLIT_FILE

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Write a deterministic Carinthia split JSON.")
    p.add_argument("--csv", required=True, help="path to carinthia.csv (comma or semicolon delimited)")
    p.add_argument("--out", default=SPLIT_FILE, help=f"output JSON path (default {SPLIT_FILE})")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--min-stratify", type=int, default=20)
    p.add_argument("--near-dup-report", default=None,
                   help="JSON from scripts/verify_dataset.py; the groups under --near-dup-key are honoured")
    p.add_argument("--near-dup-key", default="verified_near_duplicate_groups",
                   help="key in the report to read groups from (default: the verified detector). "
                        "'near_duplicate_groups' is the coarse dhash screen, which is not a valid duplicate "
                        "detector on the real archive (docs/DATASET_NOTES.md, 2026-11-03)")
    a = p.parse_args(argv)
    groups, source = None, None
    if a.near_dup_report:
        with open(a.near_dup_report) as f:
            rep = json.load(f)
        key = a.near_dup_key
        if key not in rep:
            if key == "verified_near_duplicate_groups" and "near_duplicate_groups" in rep:
                log.warning("report %s has no %r (older verify_dataset.py); falling back to the dhash "
                            "screen 'near_duplicate_groups'", a.near_dup_report, key)
                key = "near_duplicate_groups"
            else:
                raise KeyError(f"{a.near_dup_report} has no key {key!r}")
        groups = rep[key] or None
        source = f"{Path(a.near_dup_report).name}:{key}"
        other = [k for k in ("near_duplicate_groups", "verified_near_duplicate_groups") if k != key and k in rep]
        for k in other:
            log.info("not used for grouping: %s has %d groups under %r", a.near_dup_report, len(rep[k] or []), k)
        log.info("using %d near-duplicate groups from %s", len(groups or []), source)
    d = make_splits(a.csv, seed=a.seed, val_frac=a.val_frac, test_frac=a.test_frac,
                    min_stratify=a.min_stratify, out_json=a.out, near_duplicate_groups=groups,
                    near_duplicate_source=source)
    print(json.dumps({s: len(d[s]) for s in SPLIT_NAMES}), "->", a.out)
    print("per-class counts:", json.dumps(d["counts"]))
    print("near-duplicate unit size counts:", json.dumps(d["near_duplicate_unit_size_counts"]),
          "| units per side:", json.dumps(d["units_split_side_counts"]),
          f"| oversize units: {len(d['oversize_units'])} | mixed-class units: {d['n_mixed_class_units']} "
          f"({d['n_images_placed_by_another_class']} images placed by another class's rule)")
    for w in d["warnings"]:
        print("WARNING:", w)


if __name__ == "__main__":
    main()
