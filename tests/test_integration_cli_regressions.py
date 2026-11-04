"""Regression tests for the three integration bugs found by the 2026-11-03 synthetic CPU run.

1. teacher CLI: transforms must accept the PIL image the dataset yields (ToTensor present).
2. distill CLI: same.
3. bench load_model: must load the `student_state_dict` key written by semdefect.distill.train.
All CPU, synthetic data, no network, small models at 32 px, 1 epoch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def synth_split(synthetic_root: Path, synthetic_csv: Path, tmp_path_factory) -> Path:
    from semdefect.data import make_splits

    out = tmp_path_factory.mktemp("splits") / "splits.json"
    make_splits(synthetic_csv, seed=42, out_json=out)
    return out


def _data_overrides(root: Path, csv: Path, split: Path, results: Path) -> list[str]:
    return ["--set", f"data.csv_path={csv}", "--set", f"data.root={root}", "--set", f"data.split_file={split}",
            "--set", f"results_dir={results}"]


def test_teacher_cli_runs_on_pil_dataset(synthetic_root, synthetic_csv, synth_split, tmp_path):
    """Before the fix this raised TypeError: img should be Tensor Image. Got PIL.Image."""
    from semdefect.teacher.train import main

    res = tmp_path / "res"
    main(["--config", "configs/teacher_smoke.yaml", "--set", "run_name=t", "--set", "model.img_size=32",
          "--set", "train.epochs=1", "--set", "train.batch_size=16",
          *_data_overrides(synthetic_root, synthetic_csv, synth_split, res)])
    m = json.loads((res / "t" / "metrics.json").read_text())
    assert "macro_f1" in m and (res / "t" / "best.pt").exists()


def test_distill_cli_runs_on_pil_dataset(synthetic_root, synthetic_csv, synth_split, tmp_path):
    """Before the fix the tensor-only v2 transforms raised 'transform must return a torch.Tensor'."""
    from semdefect.distill.train import main

    res = tmp_path / "res"
    main(["--config", "configs/distill_smoke.yaml", "--split-file", str(synth_split),
          "--set", "run_name=d", "--set", "img_size=32", "--set", "epochs=1", "--set", "batch_size=16",
          *_data_overrides(synthetic_root, synthetic_csv, synth_split, res)])
    m = json.loads((res / "d" / "metrics.json").read_text())
    assert "macro_f1" in m and "teacher_macro_f1" in m


def test_bench_load_model_reads_student_state_dict(tmp_path):
    """Before the fix the key was ignored and the model kept its random init (missing=311)."""
    from semdefect.bench.harness import load_model
    from semdefect.distill import build_student

    ref = build_student("resnet18", num_classes=6, pretrained=False, img_size=32).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(1.0)  # make the weights distinguishable from a fresh init
    ck = tmp_path / "best.pt"
    torch.save({"student_state_dict": ref.state_dict(), "student_name": "resnet18", "num_classes": 6, "img_size": 32}, ck)
    loaded = load_model("resnet18", str(ck), kind="student")
    for (n1, a), (n2, b) in zip(ref.state_dict().items(), loaded.state_dict().items()):
        assert n1 == n2 and torch.equal(a, b), n1
