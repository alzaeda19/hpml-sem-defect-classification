"""Tests for the 2026-11-03 shared foundation: four-class metric, strict checkpoints, provenance, paths."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


def test_macro_f1_4_uses_classes_1_3_4_6():
    from semdefect.common.metrics import FOUR_CLASS_IDX, classification_report

    assert FOUR_CLASS_IDX == (0, 2, 3, 5)
    y = [0, 1, 2, 3, 4, 5]
    p = [0, 0, 2, 3, 3, 5]  # rare classes 1 and 4 (indices) wrong; populated ones right
    r = classification_report(y, p, 6)
    f1 = r.per_class_f1
    assert r.macro_f1_4 == pytest.approx(np.mean(f1[[0, 2, 3, 5]]))
    assert r.macro_f1_4 > r.macro_f1
    assert "macro_f1_4" in r.as_dict()


def test_macro_f1_4_nan_for_non_six_class():
    from semdefect.common.metrics import classification_report

    assert np.isnan(classification_report([0, 1], [0, 1], 2).macro_f1_4)


def _tiny():
    return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 6))


@pytest.mark.parametrize("key", ["model", "student_state_dict", "qat_state_dict", "state_dict", None])
def test_load_state_strict_accepts_known_keys(tmp_path, key):
    from semdefect.common.checkpoint import load_state_strict

    src = _tiny()
    p = tmp_path / "c.pt"
    torch.save(src.state_dict() if key is None else {key: src.state_dict(), "img_size": 32}, p)
    dst = _tiny()
    info = load_state_strict(dst, p)
    assert all(torch.equal(a, b) for a, b in zip(src.state_dict().values(), dst.state_dict().values()))
    assert len(info["sha256"]) == 64 and info["missing"] == [] and info["unexpected"] == []


def test_load_state_strict_fails_on_mismatch(tmp_path):
    from semdefect.common.checkpoint import CheckpointError, load_state_strict

    p = tmp_path / "c.pt"
    torch.save({"model": {"0.weight": torch.zeros(3, 4)}}, p)  # missing most keys
    with pytest.raises(CheckpointError):
        load_state_strict(_tiny(), p)
    with pytest.raises(CheckpointError):
        load_state_strict(_tiny(), tmp_path / "absent.pt")


def test_write_provenance_records_hashes(tmp_path):
    from semdefect.common.provenance import write_provenance

    split = tmp_path / "s.json"
    split.write_text("{}")
    ck = tmp_path / "c.pt"
    torch.save({"model": {}}, ck)
    out = write_provenance(tmp_path / "run", split_file=split, checkpoints=[ck], extra={"label": "x"})
    d = json.loads(out.read_text())
    assert d["split_file"]["sha256"] and d["checkpoints"][0]["sha256"] and d["label"] == "x"
    assert "torch" in d and "versions" in d and "git_commit" in d


def test_check_data_root_semicolon_layout(tmp_path):
    from semdefect.common.paths import check_data_root, csv_for_root

    (tmp_path / "data" / "images").mkdir(parents=True)
    (tmp_path / "data" / "images" / "a.jpg").write_bytes(b"x")
    csv = csv_for_root(tmp_path)
    csv.write_text("image_path;file_name;label\ndata/images/a.jpg;a.jpg;3\n")
    check_data_root(csv, tmp_path)  # real-archive layout: root contains data/
    with pytest.raises(FileNotFoundError):
        check_data_root(csv, tmp_path / "data")  # the old distill-config mistake (root: data)


def test_all_configs_use_canonical_paths():
    from semdefect.common import paths

    for cfg_path in sorted((ROOT / "configs").glob("*.yaml")):
        d = yaml.safe_load(cfg_path.read_text())["data"]
        assert d["root"] == paths.REAL_DATA_ROOT, cfg_path.name
        assert d["csv_path"] == paths.REAL_CSV, cfg_path.name
        assert d["split_file"] == paths.SPLIT_FILE, cfg_path.name


def test_sbatch_partitions_are_explicit_placeholders():
    for f in sorted((ROOT / "scripts" / "slurm").glob("*.sbatch")):
        lines = [ln for ln in f.read_text().splitlines() if ln.startswith("#SBATCH --partition")]
        assert lines, f.name
        assert all("UNVERIFIED" in ln for ln in lines), f"{f.name}: partition must stay an UNVERIFIED placeholder"


def test_real_data_and_weights_are_git_ignored():
    gi = (ROOT / ".gitignore").read_text().splitlines()
    for pat in ("/data/", "/data_real/", "/data_synthetic/", "*.pt", "*.onnx", "*.engine", "logs/"):
        assert pat in gi, pat
