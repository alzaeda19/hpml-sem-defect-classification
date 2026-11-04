"""Integration contract tests (workstream 6).

These enforce the shared contracts in docs/CONVENTIONS.md. They pass today on the bare scaffold and
keep passing as the data / teacher / distill / quant / bench modules land: anything not present yet is
skipped with a reason, never failed. CPU-only, no network, no real data.
"""
from __future__ import annotations

import re

import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "semdefect"
PACKAGES = ["data", "teacher", "distill", "quant", "bench"]
SLURM_ACCOUNT = "ece_gy_9143_b-2026fa"
EM_DASH = chr(0x2014)  # em dash, built from its code point so this file passes its own check


def _has_python(pkg_dir: Path) -> bool:
    return pkg_dir.is_dir() and any(pkg_dir.glob("*.py"))


# (a) shared constants ------------------------------------------------------------------------

def test_num_classes_and_class_names():
    import semdefect

    assert semdefect.NUM_CLASSES == 6
    assert len(semdefect.CLASS_NAMES) == 6
    assert len(set(semdefect.CLASS_NAMES)) == 6, "class names must be unique"


# (b) every workstream package that exists is importable ---------------------------------------

@pytest.mark.parametrize("pkg", PACKAGES)
def test_workstream_package_imports(pkg: str):
    pkg_dir = SRC / pkg
    if not _has_python(pkg_dir):
        pytest.skip(f"src/semdefect/{pkg}/ has no Python files yet (workstream not landed)")
    try:
        importlib.import_module(f"semdefect.{pkg}")
    except ModuleNotFoundError as e:
        # A package whose __init__ imports a sibling file that is not on disk yet is still landing.
        # Skip in that one case; any other import error (typo, missing dependency, bad code) fails.
        missing = e.name or ""
        prefix = f"semdefect.{pkg}."
        if missing.startswith(prefix) and not (pkg_dir / (missing[len(prefix):].replace(".", "/") + ".py")).exists():
            pytest.skip(f"semdefect.{pkg} is partially landed: {missing} not on disk yet")
        raise


# (c) splits contract --------------------------------------------------------------------------

def _load_make_splits():
    if not _has_python(SRC / "data"):
        pytest.skip("semdefect.data not present yet")
    data = importlib.import_module("semdefect.data")
    fn = getattr(data, "make_splits", None)
    if fn is None:
        try:
            fn = importlib.import_module("semdefect.data.splits").make_splits
        except (ImportError, AttributeError):
            pytest.skip("semdefect.data does not expose make_splits yet")
    return fn


def test_make_splits_is_disjoint_and_covers_all_rows(synthetic_csv: Path, tmp_path: Path):
    import csv

    make_splits = _load_make_splits()
    out_json = tmp_path / "splits_seed0.json"
    # CONVENTIONS: make_splits(csv_path, seed, out_json). Pass out_json by keyword so the test tolerates
    # extra keyword-only options between seed and out_json.
    make_splits(synthetic_csv, 0, out_json=out_json)
    assert out_json.exists(), "make_splits must write the JSON it was given as out_json"
    splits = json.loads(out_json.read_text())
    for key in ("train", "val", "test", "seed", "policy"):
        assert key in splits, f"split JSON missing required key {key!r}"
    train, val, test = (list(splits[k]) for k in ("train", "val", "test"))
    assert all(isinstance(x, str) for x in train + val + test), "split lists must hold file_name strings"
    s_train, s_val, s_test = set(train), set(val), set(test)
    assert len(s_train) == len(train) and len(s_val) == len(val) and len(s_test) == len(test), "duplicates inside a split"
    assert not (s_train & s_val), "train/val overlap"
    assert not (s_train & s_test), "train/test overlap"
    assert not (s_val & s_test), "val/test overlap"
    with open(synthetic_csv, newline="") as f:
        all_names = {row["file_name"] for row in csv.DictReader(f)}
    assert s_train | s_val | s_test == all_names, "splits must cover every CSV row exactly"
    assert s_train and s_val and s_test, "every split must be non-empty"
    assert int(splits["seed"]) == 0


# (d) student factory contract -----------------------------------------------------------------

def test_build_student_efficientnet_b0_shape():
    if not _has_python(SRC / "distill"):
        pytest.skip("semdefect.distill not present yet")
    distill = importlib.import_module("semdefect.distill")
    build_student = getattr(distill, "build_student", None)
    if build_student is None:
        pytest.skip("semdefect.distill.build_student not present yet")
    torch = pytest.importorskip("torch")
    try:
        model = build_student("efficientnet_b0", num_classes=6, pretrained=False)
    except TypeError:
        model = build_student(name="efficientnet_b0", num_classes=6)
    assert isinstance(model, torch.nn.Module)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 64, 64))
    assert tuple(out.shape) == (1, 6), f"student forward must map [1,3,64,64] -> [1,6], got {tuple(out.shape)}"


# (e) Slurm scripts ----------------------------------------------------------------------------

def _sbatch_files() -> list[Path]:
    return sorted((ROOT / "scripts" / "slurm").glob("*.sbatch"))


@pytest.mark.parametrize("path", _sbatch_files() or [None], ids=lambda p: p.name if p else "none")
def test_sbatch_scripts_follow_conventions(path: Path | None):
    if path is None:
        pytest.skip("no scripts/slurm/*.sbatch files yet")
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT)
    assert SLURM_ACCOUNT in text, f"{rel}: must use account {SLURM_ACCOUNT}"
    assert "set -euo pipefail" in text, f"{rel}: must 'set -euo pipefail'"
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue  # comments and #SBATCH directives
        # an actual sbatch command word (start of line or after ; & | ( or backtick), not a filename like x.sbatch
        assert not re.search(r"(^|[;&|(`]\s*)sbatch\s", stripped), \
            f"{rel}: must not invoke sbatch itself (no auto-submission): {stripped!r}"


# (f) no em dashes -----------------------------------------------------------------------------

def _prose_files() -> list[Path]:
    exts = {".py", ".md", ".yaml", ".yml", ".txt", ".sbatch", ".sh", ".toml", ".cfg"}
    files: list[Path] = []
    for top in ("src", "docs", "tests"):
        for p in (ROOT / top).rglob("*"):
            if p.is_file() and p.suffix in exts and "__pycache__" not in p.parts:
                files.append(p)
    return sorted(files)


def test_no_em_dashes_in_repo_text():
    offenders = []
    for p in _prose_files():
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if EM_DASH in text:
            lines = [i + 1 for i, ln in enumerate(text.splitlines()) if EM_DASH in ln]
            offenders.append(f"{p.relative_to(ROOT)}: lines {lines[:5]}")
    assert not offenders, "em dash (U+2014) found in:\n  " + "\n  ".join(offenders)
