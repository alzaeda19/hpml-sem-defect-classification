"""make_splits / load_split determinism and leakage safety, plus scripts/verify_dataset.py."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from semdefect import CLASS_NAMES
from semdefect.data import load_split, make_splits

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def _labels(csv_path):
    return {r["file_name"]: int(r["label"]) for r in csv.DictReader(open(csv_path))}


def test_splits_are_a_partition_and_deterministic(synthetic_csv, tmp_path):
    a = make_splits(synthetic_csv, seed=42, out_json=tmp_path / "a.json")
    b = make_splits(synthetic_csv, seed=42, out_json=tmp_path / "b.json")
    assert a == b
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    names = [f for s in SPLITS for f in a[s]]
    assert len(names) == len(set(names)) == 192
    assert a["seed"] == 42 and isinstance(a["policy"], str) and "leave-k-out" in a["policy"]
    c = make_splits(synthetic_csv, seed=7)
    assert set(c["train"]) != set(a["train"])  # the seed does change the stratified part
    assert set(c["val"]) & set(c["test"]) == set()


def test_rare_classes_in_every_split_and_counts(synthetic_csv):
    d = make_splits(synthetic_csv, seed=42)
    labels = _labels(synthetic_csv)
    per = {s: {c: 0 for c in range(1, 7)} for s in SPLITS}
    for s in SPLITS:
        for f in d[s]:
            per[s][labels[f]] += 1
    # class 2 (8 images) -> 6/1/1, class 5 (4 images) -> 2/1/1
    assert (per["train"][2], per["val"][2], per["test"][2]) == (6, 1, 1)
    assert (per["train"][5], per["val"][5], per["test"][5]) == (2, 1, 1)
    for c in range(1, 7):
        for s in SPLITS:
            assert per[s][c] >= 1, f"class {c} missing from {s}"
    # stratified classes are near 70/15/15
    assert per["val"][6] == 12 and per["test"][6] == 12 and per["train"][6] == 56
    # the recorded counts match
    for s in SPLITS:
        for c in range(1, 7):
            assert d["counts"][s][CLASS_NAMES[c - 1]] == per[s][c]


def test_near_duplicate_groups_stay_together(synthetic_csv):
    labels = _labels(synthetic_csv)
    names = sorted(f for f, l in labels.items() if l == 6)
    base = make_splits(synthetic_csv, seed=42)
    # pick two class-6 images that the plain split separates, and force them together
    where = {f: s for s in SPLITS for f in base[s]}
    pair = None
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if where[names[i]] != where[names[j]]:
                pair = [names[i], names[j]]
                break
        if pair:
            break
    assert pair is not None
    groups = [pair, names[:3]]  # also a 3-member group
    d = make_splits(synthetic_csv, seed=42, near_duplicate_groups=groups)
    where2 = {f: s for s in SPLITS for f in d[s]}
    for g in groups:
        assert len({where2[f] for f in g}) == 1
    assert d["near_duplicate_groups"] == sorted(sorted(g) for g in groups)
    assert len({f for s in SPLITS for f in d[s]}) == 192


def test_load_split_roundtrip_and_validation(synthetic_csv, tmp_path):
    out = tmp_path / "s.json"
    d = make_splits(synthetic_csv, seed=42, out_json=out)
    assert load_split(out) == d
    bad = dict(d)
    bad["val"] = d["val"] + d["test"][:1]
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_split(tmp_path / "bad.json")


def test_cli_writes_split(synthetic_csv, tmp_path):
    out = tmp_path / "cli.json"
    r = subprocess.run([sys.executable, "-m", "semdefect.data.splits", "--csv", str(synthetic_csv),
                        "--out", str(out), "--seed", "42"], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert load_split(out) == make_splits(synthetic_csv, seed=42)


def test_verify_dataset_script(synthetic_root, tmp_path):
    out = tmp_path / "verify.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_dataset.py"),
                        "--root", str(synthetic_root), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    for k in ("n_rows", "class_counts", "size_distribution", "modes", "mean_bytes_per_file",
              "border_width_hist", "near_duplicate_pairs", "near_duplicate_groups", "params"):
        assert k in rep, k
    assert rep["n_rows"] == 192 and rep["n_missing_files"] == 0
    assert rep["size_distribution"] == {"64x64": 192}
    assert rep["modes"] == {"L": 192}
    assert rep["mean_bytes_per_file"] > 0
    assert rep["class_counts"]["c2"] == 8 and rep["class_counts"]["c5"] == 4
    # the synthetic set reproduces the documented border widths: 3 px for defects, 2 px for class 6
    assert rep["border_width_hist"]["c6_no_defect"] == {"2": 80}
    assert rep["border_width_hist"]["c1"] == {"3": 40}
    assert "rows: 192" in r.stdout
