"""Regression tests for the teacher review fixes (data roots, run names, test hold-out, selection,
provenance, profiling numerics, sbatch guards). CPU only, synthetic data or random tensors, no network.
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
from semdefect.teacher import build_teacher, train_teacher
from semdefect.teacher.train import DEFAULT_CFG, is_better, load_config

torch.set_num_threads(1)
REPO = Path(__file__).resolve().parents[1]


def _tiny(n, seed):
    g = torch.Generator().manual_seed(seed)
    return TensorDataset(torch.randn(n, 3, 32, 32, generator=g), torch.arange(n) % 6)


def _cfg(tmp_path, **kw):
    cfg = {
        "run_name": "t", "results_dir": str(tmp_path), "seed": 0,
        "model": {"name": "resnet18", "pretrained": False, "img_size": 32, "drop_path": 0.0},
        "data": {"num_workers": 0, "split_file": None},
        "train": {"epochs": 1, "batch_size": 8, "warmup_epochs": 0, "amp": False, "log_every": 0},
    }
    cfg.update(kw)
    return cfg


# 1. data roots ------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["teacher_dinov2", "teacher_smoke"])
def test_teacher_configs_use_canonical_data_paths(name):
    c = yaml.safe_load((REPO / "configs" / f"{name}.yaml").read_text())
    assert c["data"]["csv_path"] == paths.REAL_CSV
    assert c["data"]["root"] == paths.REAL_DATA_ROOT
    assert c["data"]["split_file"] == paths.SPLIT_FILE
    assert c["eval"]["test"] is False


def test_teacher_cli_wrong_root_fails_before_compute(synthetic_root, synthetic_csv, tmp_path, monkeypatch):
    import semdefect.teacher.train as tt

    def _boom(*a, **k):
        raise AssertionError("model was built before the data root was checked")

    monkeypatch.setattr(tt, "build_teacher", _boom)
    res = tmp_path / "res"
    with pytest.raises(FileNotFoundError, match="first image not found"):
        tt.main(["--config", "configs/teacher_smoke.yaml", "--set", f"data.csv_path={synthetic_csv}",
                 "--set", f"data.root={synthetic_root / 'data'}", "--set", f"results_dir={res}"])
    assert not res.exists()


# 2. run-name chain --------------------------------------------------------------------------------
def test_teacher_default_run_name_matches_canonical_checkpoint():
    assert DEFAULT_CFG["run_name"] == paths.TEACHER_RUN == "teacher_dinov2_224"
    assert load_config(REPO / "configs" / "teacher_dinov2.yaml")["run_name"] == paths.TEACHER_RUN
    assert paths.TEACHER_CKPT == "results/teacher_dinov2_224/best.pt"


# 4. selection -------------------------------------------------------------------------------------
def test_selection_uses_macro_f1_4_then_val_loss():
    assert is_better(0.6, 9.0, 0.5, 0.1)          # higher four-class F1 wins even with worse loss
    assert not is_better(0.5, 0.1, 0.6, 9.0)
    assert is_better(0.5, 0.2, 0.5, 0.3)          # tie on F1: lower loss wins
    assert not is_better(0.5, 0.3, 0.5, 0.3)      # exact tie keeps the earlier epoch
    assert is_better(0.0, 1.0, float("-inf"), float("inf"))
    assert not is_better(float("nan"), 0.0, 0.1, 1.0)


def test_checkpoint_records_selection_and_img_size(tmp_path):
    train_teacher(_cfg(tmp_path), _tiny(16, 0), _tiny(12, 1))
    ck = torch.load(tmp_path / "t" / "best.pt", map_location="cpu", weights_only=False)
    assert ck["selection_metric"] == "val_macro_f1_4" and "val_macro_f1_4" in ck
    assert ck["img_size"] == 32 and ck["timm_name"] == "resnet18"


# 5. test hold-out ---------------------------------------------------------------------------------
def test_test_split_not_evaluated_by_default(tmp_path):
    m = train_teacher(_cfg(tmp_path), _tiny(16, 0), _tiny(12, 1))
    assert "test" not in m and m["test_evaluated"] is False
    with pytest.raises(ValueError, match="held out"):
        train_teacher(_cfg(tmp_path), _tiny(16, 0), _tiny(12, 1), test_ds=_tiny(6, 2))


# 6. provenance ------------------------------------------------------------------------------------
def test_teacher_writes_provenance_with_split_hash(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [], "val": [], "test": []}))
    train_teacher(_cfg(tmp_path, data={"num_workers": 0, "split_file": str(split)}), _tiny(16, 0), _tiny(12, 1))
    prov = json.loads((tmp_path / "t" / "provenance.json").read_text())
    assert prov["run_kind"] == "teacher_train"
    assert prov["split_file"]["path"] == str(split) and len(prov["split_file"]["sha256"]) == 64
    assert "git_commit" in prov and prov["flags"]["eval_test"] is False


# 8. profile numerics, strict checkpoint, provenance -----------------------------------------------
@pytest.fixture
def _restore_cudnn():
    b, d = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = b, d


def test_profile_cli_nondeterministic_flags_and_provenance(tmp_path, _restore_cudnn):
    from semdefect.teacher.profile import main

    torch.backends.cudnn.deterministic = True  # a previous training call may have set this
    m = build_teacher("resnet18", num_classes=6, pretrained=False, img_size=32, drop_path=0.0)
    ck = tmp_path / "best.pt"
    torch.save({"model": m.state_dict(), "img_size": 32, "timm_name": "resnet18"}, ck)
    out = tmp_path / "prof"
    res = main(["--model", "resnet18", "--checkpoint", str(ck), "--batch-size", "2", "--img-size", "32",
                "--steps", "2", "--warmup", "1", "--device", "cpu", "--out", str(out)])
    assert res["numerics"]["cudnn_benchmark"] is True
    assert res["numerics"]["cudnn_deterministic"] is False
    for k in ("cudnn_allow_tf32", "matmul_allow_tf32", "float32_matmul_precision"):
        assert k in res["numerics"]
    assert res["checkpoint"]["sha256"] and res["pretrained_backbone"] is False
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["run_kind"] == "teacher_profile" and prov["checkpoints"][0]["path"] == str(ck)
    assert json.loads((out / "metrics.json").read_text())["numerics"]["cudnn_benchmark"] is True


def test_profile_cli_rejects_mismatched_checkpoint(tmp_path, _restore_cudnn):
    from semdefect.common.checkpoint import CheckpointError
    from semdefect.teacher.profile import main

    sd = build_teacher("resnet18", num_classes=6, pretrained=False).state_dict()
    sd.pop("fc.weight")
    ck = tmp_path / "bad.pt"
    torch.save({"model": sd}, ck)
    with pytest.raises(CheckpointError):
        main(["--model", "resnet18", "--checkpoint", str(ck), "--batch-size", "1", "--img-size", "32",
              "--steps", "1", "--warmup", "0", "--device", "cpu", "--out", str(tmp_path / "p")])


# 9. sbatch ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["teacher_finetune", "teacher_profile"])
def test_teacher_sbatch_guards_and_placeholders(name, tmp_path):
    f = REPO / "scripts" / "slurm" / f"{name}.sbatch"
    text = f.read_text()
    assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
    part = [ln for ln in text.splitlines() if ln.startswith("#SBATCH --partition")]
    assert part == ["#SBATCH --partition=UNVERIFIED_SET_ME"]
    assert "mkdir -p logs" in text.split("set -euo pipefail")[0]  # header note before the body
    assert "git rev-parse HEAD" in text and "HF_HUB_OFFLINE" in text
    assert "results/teacher_dinov2/" not in text
    if name == "teacher_profile":
        assert "results/teacher_dinov2_224/best.pt" in text
    r = subprocess.run(["bash", str(f)], cwd=tmp_path, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert r.returncode == 2 and "repo root" in r.stderr
