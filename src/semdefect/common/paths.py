"""Canonical data roots, split file and run names. Every config, CLI default and sbatch script uses these.

Data root convention (matches the real Zenodo 10715190 archive, inspected 2026-11-03):
    <root>/data/carinthia.csv            semicolon-delimited: image_path;file_name;label
    <root>/data/images/<hash>.jpg        image_path in the CSV is relative to <root>
`data.root` is the directory that CONTAINS `data/`; `data.csv_path` is `<root>/data/carinthia.csv`.

Real data lives in the git-ignored `data_real/carinthia/` (extracted from data.zip). The legacy `data/`
directory and `data_synthetic/` are never written by default code paths.

Run-name chain (producer -> consumer), all under results/:
    teacher_dinov2_224/best.pt         teacher.train (key "model")      -> distill, bench, profile
    distill_effb0/best.pt              distill.train single run (key "student_state_dict")
    distill_effb0/T<T>_a<alpha>/best.pt  distill.train --sweep
    export_effb0/                      quant export: student_fp32.onnx, student_qdq_ptq.onnx,
                                       student_qdq_qat.onnx, *.engine
    bench_<name>/                      bench.harness (bench.csv, bench_meta.json, parity.json)
"""
from __future__ import annotations

from pathlib import Path

REAL_DATA_ROOT = "data_real/carinthia"
REAL_CSV = f"{REAL_DATA_ROOT}/data/carinthia.csv"
SPLIT_FILE = "splits/carinthia_seed42.json"   # tracked in git (not under the ignored data/ dirs)

TEACHER_RUN = "teacher_dinov2_224"
TEACHER_CKPT = f"results/{TEACHER_RUN}/best.pt"
STUDENT_RUN = "distill_effb0"
STUDENT_CKPT = f"results/{STUDENT_RUN}/best.pt"
EXPORT_DIR = "results/export_effb0"


def csv_for_root(root: str | Path) -> Path:
    return Path(root) / "data" / "carinthia.csv"


def check_data_root(csv_path: str | Path, root: str | Path) -> None:
    """Fail fast with an actionable message if the CSV or the first image is not where expected."""
    from semdefect.data.dataset import read_csv_rows  # lazy: data owns the CSV parser

    csv_path, root = Path(csv_path), Path(root)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}. Convention: root contains data/carinthia.csv "
                                f"(real data: {REAL_CSV}, root {REAL_DATA_ROOT}).")
    rows = read_csv_rows(csv_path)
    if not rows:
        raise ValueError(f"CSV has no rows: {csv_path}")
    first = root / rows[0]["image_path"]
    if not first.is_file():
        raise FileNotFoundError(f"first image not found: {first}. data.root must be the directory that "
                                f"contains data/ (got root={root}).")
