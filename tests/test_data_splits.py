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


def test_oversize_group_goes_to_train_with_warning(synthetic_csv, caplog):
    """A chained near-duplicate unit larger than the val/test quota is kept whole in train,
    logged, reported, and the split stays a deterministic partition (no crash, no rejection)."""
    labels = _labels(synthetic_csv)
    c6 = sorted(f for f, l in labels.items() if l == 6)  # 80 images: quotas 12 val / 12 test
    big = c6[:20]  # larger than either quota
    small = c6[20:23]  # fits
    with caplog.at_level("WARNING", logger="semdefect.data.splits"):
        d = make_splits(synthetic_csv, seed=42, near_duplicate_groups=[big, small])
    assert any("assigned to train" in r.getMessage() for r in caplog.records)
    assert set(big) <= set(d["train"])
    where = {f: s for s in SPLITS for f in d[s]}
    assert len({where[f] for f in small}) == 1
    assert len({f for s in SPLITS for f in d[s]}) == 192
    assert d["near_duplicate_unit_sizes"] == [20, 3]
    assert d["near_duplicate_unit_size_counts"] == {"3": 1, "20": 1}
    assert len(d["oversize_units"]) == 1
    ov = d["oversize_units"][0]
    assert ov["size"] == 20 and ov["class"] == "c6_no_defect" and ov["assigned"] == "train"
    q = d["quotas"]["c6_no_defect"]
    assert (q["target_val"], q["target_test"]) == (12, 12)
    assert (q["val"], q["test"]) == (12, 12)  # quotas still met from the remaining 60 images
    assert d["warnings"] and "units larger than" in d["policy"]
    assert make_splits(synthetic_csv, seed=42, near_duplicate_groups=[small, big]) == d


def test_oversize_group_in_rare_class_and_unfillable_quota(synthetic_csv, caplog):
    labels = _labels(synthetic_csv)
    c5 = sorted(f for f, l in labels.items() if l == 5)  # 4 images, quota 1 / 1
    with caplog.at_level("WARNING", logger="semdefect.data.splits"):
        d = make_splits(synthetic_csv, seed=42, near_duplicate_groups=[c5[:3]])
    q = d["quotas"]["c5"]
    assert q["train"] == 3 and q["val"] == 1 and q["test"] == 0  # one image left: val only
    assert any("test has 0 images, target 1" in w for w in d["warnings"])
    assert len({f for s in SPLITS for f in d[s]}) == 192


def test_no_groups_reports_empty_unit_stats(synthetic_csv):
    d = make_splits(synthetic_csv, seed=42)
    assert d["near_duplicate_unit_sizes"] == [] and d["oversize_units"] == [] and d["warnings"] == []
    assert d["quotas"]["c2"] == {"mode": "leave-k-out", "n_images": 8, "n_units": 8, "target_val": 1,
                                 "target_test": 1, "train": 6, "val": 1, "test": 1}
    assert len(d["source_csv_sha256"]) == 64


def test_cli_default_out_is_canonical_split_file():
    from semdefect.common.paths import SPLIT_FILE
    r = subprocess.run([sys.executable, "-m", "semdefect.data.splits", "--help"], capture_output=True,
                       text=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and SPLIT_FILE in r.stdout


def test_verify_dataset_new_keys_and_crop(synthetic_root, tmp_path):
    out = tmp_path / "verify.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_dataset.py"),
                        "--root", str(synthetic_root), "--out", str(out), "--max-pairs-in-report", "3"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    assert rep["params"]["crop_right_px_before_hash"] == 4  # default: hash what the model sees
    assert rep["size_distribution_per_class"]["c2"] == {"64x64": 8}
    assert rep["modes_per_class"]["c6_no_defect"] == {"L": 80}
    assert set(rep["mean_bytes_per_class"]) == set(CLASS_NAMES)
    assert sum(int(k) * v for k, v in rep["near_duplicate_group_size_counts"].items()) == \
        rep["n_images_in_near_duplicate_groups"] == sum(len(g) for g in rep["near_duplicate_groups"])
    assert len(rep["near_duplicate_pairs"]) <= 3
    assert rep["near_duplicate_pairs_truncated"] == (rep["n_near_duplicate_pairs"] > 3)
    assert rep["n_exact_duplicate_groups"] == 0
    # border width is still measured on the uncropped image
    assert rep["border_width_hist"]["c6_no_defect"] == {"2": 80}


def test_verify_near_duplicates_any_hash_size():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from verify_dataset import near_duplicates
    finally:
        sys.path.pop(0)
    x = (1 << 255) | (1 << 130)  # needs more than 64 bits
    far = ((1 << 64) - 1) << 100
    hashes = {"a": x, "b": x ^ 0b1, "c": x ^ 0b111, "d": x ^ far}  # a-b 1, b-c 2, a-c 3
    pairs, groups = near_duplicates(hashes, max_dist=2, n_bits=256)
    assert {(p["a"], p["b"]) for p in pairs} == {("a", "b"), ("b", "c")}
    assert groups == [["a", "b", "c"]]  # chained through b


@pytest.fixture(scope="module")
def dup_root(synthetic_root, tmp_path_factory):
    """Synthetic root plus one re-encoded copy of an existing class-6 image (a true near-duplicate)."""
    import shutil

    import numpy as np
    from PIL import Image

    root = tmp_path_factory.mktemp("dup_root")
    shutil.copytree(synthetic_root / "data", root / "data")
    labels = _labels(root / "data" / "carinthia.csv")
    src = sorted(f for f, l in labels.items() if l == 6)[0]
    with Image.open(root / "data" / "images" / src) as im:
        # Lossless copy with a +2 brightness offset: a pixel-level near-duplicate that is not byte-identical.
        # (A lossy re-encode is not used: the 64 px synthetic images are mostly noise, so JPEG noise would
        # dominate them; the real-data threshold is not tuned to this fixture.)
        arr = np.clip(np.asarray(im.convert("L"), np.int16) + 2, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(root / "data" / "images" / "dup.jpg", format="PNG")
    with open(root / "data" / "carinthia.csv", "a") as f:
        f.write("data/images/dup.jpg,dup.jpg,6\n")
    return root, src


def test_verified_detector_finds_reencoded_copy_only(dup_root, tmp_path):
    root, src = dup_root
    out = tmp_path / "verify.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_dataset.py"),
                        "--root", str(root), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    assert rep["verified_near_duplicate_groups"] == [sorted([src, "dup.jpg"])]
    assert rep["n_verified_near_duplicate_pairs"] == 1 and rep["n_cross_class_verified_pairs"] == 0
    assert rep["verified_group_size_counts"] == {"2": 1}
    assert rep["top_candidates_by_full_r"][0]["full_r"] >= rep["params"]["verify_min_r"]
    assert "verified detector" in r.stdout
    # the split CLI uses the verified groups by default and records the source
    split = tmp_path / "split.json"
    r2 = subprocess.run([sys.executable, "-m", "semdefect.data.splits", "--csv", str(root / "data" / "carinthia.csv"),
                         "--near-dup-report", str(out), "--out", str(split)], capture_output=True, text=True,
                        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r2.returncode == 0, r2.stderr
    d = load_split(split)
    assert d["near_duplicate_source"] == "verify.json:verified_near_duplicate_groups"
    assert d["near_duplicate_groups"] == [sorted([src, "dup.jpg"])]
    where = {f: s for s in SPLITS for f in d[s]}
    assert where[src] == where["dup.jpg"]


def test_split_cli_falls_back_to_dhash_groups_for_old_reports(synthetic_csv, tmp_path):
    labels = _labels(synthetic_csv)
    pair = sorted(f for f, l in labels.items() if l == 6)[:2]
    old = tmp_path / "old_report.json"
    old.write_text(json.dumps({"near_duplicate_groups": [pair]}))
    out = tmp_path / "s.json"
    r = subprocess.run([sys.executable, "-m", "semdefect.data.splits", "--csv", str(synthetic_csv),
                        "--near-dup-report", str(old), "--out", str(out)], capture_output=True, text=True,
                       env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert "falling back" in r.stderr
    d = load_split(out)
    assert d["near_duplicate_source"] == "old_report.json:near_duplicate_groups"
    assert d["near_duplicate_groups"] == [pair]
