"""Regression tests for the distillation review fixes (data roots, run names, strict teacher checkpoint,
val four-class selection and drop, test hold-out, provenance, sweep resume, sbatch guards).
CPU only, synthetic data or random tensors, no network.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import TensorDataset

from semdefect.common import paths
from semdefect.common.checkpoint import CheckpointError
from semdefect.distill import build_student, distill, run_sweep
from semdefect.distill.train import DEFAULT_CFG, _build_teacher_from_cfg, is_better, load_cfg

torch.set_num_threads(1)
REPO = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def tiny_data():
    g = torch.Generator().manual_seed(0)
    tr = TensorDataset(torch.randn(16, 3, 32, 32, generator=g), torch.arange(16) % 6)
    va = TensorDataset(torch.randn(12, 3, 32, 32, generator=g), torch.arange(12) % 6)
    te = TensorDataset(torch.randn(6, 3, 32, 32, generator=g), torch.arange(6) % 6)
    return tr, va, te


def _cfg(tmp_path, **kw):
    cfg = {
        "run_name": "r", "results_dir": str(tmp_path / "results"), "seed": 0, "epochs": 1, "batch_size": 8,
        "img_size": 32, "amp": False, "device": "cpu", "num_workers": 0, "log_every": 0,
        "student": {"name": "resnet18", "pretrained": False},
        "teacher": {"name": "resnet18", "source": "timm"},
        "data": {"split_file": None},
    }
    cfg.update(kw)
    return cfg


def _rn18():
    return build_student("resnet18", pretrained=False, img_size=32)


# 1. data roots ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["distill_effb0", "distill_mobilevit", "distill_smoke"])
def test_distill_configs_use_canonical_data_paths(name):
    c = yaml.safe_load((REPO / "configs" / f"{name}.yaml").read_text())
    assert c["data"] == {"csv_path": paths.REAL_CSV, "root": paths.REAL_DATA_ROOT, "split_file": paths.SPLIT_FILE}
    assert c["eval"]["test"] is False
    # root must contain data/, so <root>/data/carinthia.csv is the CSV (the old root "data" gave data/data/)
    assert str(paths.csv_for_root(c["data"]["root"])) == c["data"]["csv_path"]


def test_distill_cli_wrong_root_fails_before_compute(synthetic_root, synthetic_csv, tmp_path, monkeypatch):
    import semdefect.distill.train as dt

    def _boom(*a, **k):
        raise AssertionError("teacher was built before the data root was checked")

    monkeypatch.setattr(dt, "_build_teacher_from_cfg", _boom)
    with pytest.raises(FileNotFoundError, match="first image not found"):
        dt.main(["--config", "configs/distill_smoke.yaml", "--set", f"data.csv_path={synthetic_csv}",
                 "--set", f"data.root={synthetic_root / 'data'}", "--set", f"results_dir={tmp_path / 'res'}"])
    assert not (tmp_path / "res").exists()


# 2. run-name chain --------------------------------------------------------------------------------
def test_distill_run_names_and_teacher_path_chain():
    assert DEFAULT_CFG["run_name"] == paths.STUDENT_RUN
    assert load_cfg(REPO / "configs" / "distill_effb0.yaml")["run_name"] == paths.STUDENT_RUN
    text = (REPO / "scripts" / "slurm" / "distill_sweep.sbatch").read_text()
    assert f'TEACHER_CKPT="${{TEACHER_CKPT:-{paths.TEACHER_CKPT}}}"' in text
    assert f'SPLIT_FILE="${{SPLIT_FILE:-{paths.SPLIT_FILE}}}"' in text
    for name in ("distill_effb0", "distill_mobilevit"):
        assert "results/teacher_dinov2/" not in (REPO / "configs" / f"{name}.yaml").read_text()


# 3. strict teacher checkpoint ---------------------------------------------------------------------
def _teacher_ckpt(tmp_path, drop_key=None, name="t.pt"):
    from semdefect.teacher import build_teacher

    sd = build_teacher("resnet18", num_classes=6, pretrained=False, img_size=32, drop_path=0.0).state_dict()
    if drop_key:
        sd.pop(drop_key)
    p = tmp_path / name
    torch.save({"model": sd, "timm_name": "resnet18", "img_size": 32}, p)
    return p


def test_semdefect_teacher_requires_checkpoint():
    cfg = load_cfg(REPO / "configs" / "distill_effb0.yaml")
    with pytest.raises(ValueError, match="--teacher-ckpt"):
        _build_teacher_from_cfg(cfg, None, CPU)
    cfg["teacher"]["allow_untrained"] = True  # never allowed for the real teacher
    with pytest.raises(ValueError, match="--teacher-ckpt"):
        _build_teacher_from_cfg(cfg, None, CPU)


def test_timm_standin_needs_explicit_allow_untrained():
    cfg = load_cfg(REPO / "configs" / "distill_smoke.yaml")
    assert cfg["teacher"]["allow_untrained"] is True
    _, info = _build_teacher_from_cfg(cfg, None, CPU)
    assert info["untrained"] is True and info["checkpoint"] is None
    cfg["teacher"]["allow_untrained"] = False
    with pytest.raises(ValueError, match="allow_untrained"):
        _build_teacher_from_cfg(cfg, None, CPU)


def test_semdefect_teacher_strict_load_ok_and_mismatch_fails(tmp_path):
    cfg = load_cfg(REPO / "configs" / "distill_smoke.yaml",
                   ["teacher.source=semdefect.teacher", "teacher.name=resnet18", "img_size=32"])
    good = _teacher_ckpt(tmp_path)
    teacher, info = _build_teacher_from_cfg(cfg, str(good), CPU)
    assert info["untrained"] is False and info["checkpoint"]["key"] == "model"
    assert len(info["checkpoint"]["sha256"]) == 64
    ref = torch.load(good, map_location="cpu", weights_only=False)["model"]
    assert torch.equal(teacher.state_dict()["fc.weight"], ref["fc.weight"])
    with pytest.raises(CheckpointError):
        _build_teacher_from_cfg(cfg, str(_teacher_ckpt(tmp_path, drop_key="fc.bias", name="bad.pt")), CPU)
    cfg["teacher"]["name"] = "tiny"  # checkpoint holds resnet18
    with pytest.raises(CheckpointError, match="holds"):
        _build_teacher_from_cfg(cfg, str(good), CPU)


def test_untrained_teacher_recorded_in_metrics(tmp_path, tiny_data):
    tr, va, _ = tiny_data
    cfg = load_cfg(REPO / "configs" / "distill_smoke.yaml",
                   [f"results_dir={tmp_path}", "run_name=u", "device=cpu", "data.split_file=null"])
    teacher, info = _build_teacher_from_cfg(cfg, None, CPU)
    m = distill(cfg, teacher, _rn18(), tr, va, teacher_info=info)
    on_disk = json.loads((tmp_path / "u" / "metrics.json").read_text())
    assert m["teacher_untrained"] is True and on_disk["teacher_untrained"] is True
    assert on_disk["teacher_source"] == "timm" and on_disk["teacher_checkpoint"] is None


# 4. selection -------------------------------------------------------------------------------------
def test_selection_rule_macro_f1_4_then_loss():
    assert is_better(0.6, 5.0, 0.5, 0.1)
    assert is_better(0.5, 0.1, 0.5, 0.2)
    assert not is_better(0.5, 0.2, 0.5, 0.2)
    assert not is_better(float("nan"), 0.0, 0.0, 1.0)


# 5 + 6. test hold-out and provenance --------------------------------------------------------------
def test_test_split_opt_in_and_provenance(tmp_path, tiny_data):
    tr, va, te = tiny_data
    ck = _teacher_ckpt(tmp_path)
    split = tmp_path / "split.json"
    split.write_text("{}")
    info = {"source": "semdefect.teacher", "name": "resnet18", "untrained": False,
            "checkpoint": {"path": str(ck), "sha256": "x", "key": "model"}}
    with pytest.raises(ValueError, match="held out"):
        distill(_cfg(tmp_path), _rn18(), _rn18(), tr, va, test_ds=te)
    m = distill(_cfg(tmp_path, run_name="final", eval={"test": True}, data={"split_file": str(split)}),
                _rn18(), _rn18(), tr, va, teacher_info=info, test_ds=te)
    assert m["test_evaluated"] is True and m["test"]["student"]["num_samples"] == 6
    assert m["test"]["macro_f1_drop_metric"] == "macro_f1_4"
    prov = json.loads((tmp_path / "results" / "final" / "provenance.json").read_text())
    assert prov["run_kind"] == "distill" and prov["flags"]["eval_test"] is True
    assert prov["split_file"]["path"] == str(split)
    assert prov["checkpoints"][0]["path"] == str(ck) and len(prov["checkpoints"][0]["sha256"]) == 64


# 7. sweep resume ----------------------------------------------------------------------------------
def test_sweep_skips_existing_unless_force(tmp_path, tiny_data):
    tr, va, _ = tiny_data
    teacher = _rn18()
    calls = []

    def factory():
        calls.append(1)
        return _rn18()

    cfg = _cfg(tmp_path, run_name="sw")
    run_sweep(cfg, teacher, factory, tr, va, temperatures=[2.0], alphas=[0.7])
    out = tmp_path / "results" / "sw" / "T2_a0.7" / "metrics.json"
    assert out.is_file() and len(calls) == 1
    before = out.stat().st_mtime_ns
    rows = run_sweep(cfg, teacher, factory, tr, va, temperatures=[2.0, 4.0], alphas=[0.7])
    assert len(calls) == 2  # only T4 ran
    assert [r["skipped_existing"] for r in rows] == [True, False]
    assert out.stat().st_mtime_ns == before
    rows = run_sweep(cfg, teacher, factory, tr, va, temperatures=[2.0], alphas=[0.7], force=True)
    assert len(calls) == 3 and rows[0]["skipped_existing"] is False


# 9. sbatch ----------------------------------------------------------------------------------------
def test_distill_sbatch_guards_and_placeholders(tmp_path):
    f = REPO / "scripts" / "slurm" / "distill_sweep.sbatch"
    text = f.read_text()
    assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
    part = [ln for ln in text.splitlines() if ln.startswith("#SBATCH --partition")]
    assert part == ["#SBATCH --partition=UNVERIFIED_SET_ME"]
    assert "mkdir -p logs" in text.split("set -euo pipefail")[0]
    assert "HF_HOME" in text and "HF_HUB_OFFLINE" in text and "git rev-parse HEAD" in text
    r = subprocess.run(["bash", str(f)], cwd=tmp_path, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert r.returncode == 2 and "repo root" in r.stderr
