"""scripts/leak_probe.py on the synthetic fixture: the positive control (uncropped right strip)
must detect the synthetic 2 px vs 3 px border, and the test split must never be read."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from semdefect.data import make_splits

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "leak_probe.py"


@pytest.fixture(scope="module")
def probe_root(synthetic_root, tmp_path_factory):
    """Copy of the synthetic root with every TEST image deleted, plus its split file."""
    root = tmp_path_factory.mktemp("probe_root")
    shutil.copytree(synthetic_root / "data", root / "data")
    split_file = root / "split.json"
    d = make_splits(root / "data" / "carinthia.csv", seed=42, out_json=split_file)
    for name in d["test"]:
        (root / "data" / "images" / name).unlink()
    return root, split_file, d


def _run(args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"})


def test_positive_control_detects_uncropped_border_without_test_images(probe_root, tmp_path):
    root, split_file, d = probe_root
    out = tmp_path / "probe.json"
    r = _run(["--root", str(root), "--split-file", str(split_file), "--splits", "train",
              "--out", str(out), "--bootstrap", "200", "--strip", "8"])
    assert r.returncode == 0, r.stderr  # succeeds although every test image was deleted
    rep = json.loads(out.read_text())
    assert rep["data"]["test_split_read"] is False
    assert rep["data"]["n_images"] == len(d["train"])
    pc = rep["positive_control"]
    assert pc["sensitive"] is True and pc["auc"] >= 0.95, pc
    assert rep["strips"]["right_uncropped"]["c6_vs_rest"]["ci95"][0] > 0.5
    for k in ("right", "left", "top", "bottom", "right_block4", "left_block4", "right_uncropped"):
        s = rep["strips"][k]
        assert 0.0 <= s["c6_vs_rest"]["auc"] <= 1.0
        lo, hi = s["c6_vs_rest"]["ci95"]
        assert lo <= hi
        assert s["macro_ovr"]["classes"] == ["c1", "c3", "c4", "c6_no_defect"]  # >= 20 train images
    assert "right:c6_vs_rest" in rep["verdicts"]
    assert any("NOT proof" in rule for rule in rep["interpretation_rules"])
    assert "positive control" in r.stdout


def test_refuses_test_split(probe_root, tmp_path):
    root, split_file, _ = probe_root
    r = _run(["--root", str(root), "--split-file", str(split_file), "--splits", "train,test",
              "--out", str(tmp_path / "x.json"), "--bootstrap", "10"])
    assert r.returncode != 0 and "never reads the test split" in r.stderr
