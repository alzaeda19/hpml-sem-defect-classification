# Conventions every workstream follows

Read this before editing anything. Each workstream owns one package under
`src/semdefect/` and its own tests and Slurm script. Do not edit another
workstream's files; if you need an interface change, write it as a note in
`docs/INTERFACE_REQUESTS.md` (append-only) and code around it in your own module.

## Ownership map

| Workstream | Owns | Must not touch |
| --- | --- | --- |
| 1 Data | `src/semdefect/data/`, `tests/test_data_*.py`, `scripts/verify_dataset.py`, `docs/DATASET_NOTES.md` | everything else |
| 2 Teacher | `src/semdefect/teacher/`, `tests/test_teacher_*.py`, `scripts/slurm/teacher_*.sbatch`, `configs/teacher*.yaml` | everything else |
| 3 Distill | `src/semdefect/distill/`, `tests/test_distill_*.py`, `scripts/slurm/distill_*.sbatch`, `configs/distill*.yaml` | everything else |
| 4 Quant/Export | `src/semdefect/quant/`, `tests/test_quant_*.py`, `scripts/slurm/quant_*.sbatch`, `docs/EXPORT_FEASIBILITY.md` | everything else |
| 5 Bench | `src/semdefect/bench/`, `tests/test_bench_*.py`, `scripts/slurm/bench_*.sbatch`, `docs/BENCH_PROTOCOL.md` | everything else |
| 6 Integration | `tests/test_integration_*.py`, `docs/midpoint_report_template.md`, `docs/PLAN.md`, `Makefile`, `.github/` (none yet) | module internals |
| Shared (frozen) | `src/semdefect/common/`, `src/semdefect/__init__.py`, `tests/conftest.py`, `pyproject.toml` | changes need a note in INTERFACE_REQUESTS.md |

## Shared contracts

- Labels: `carinthia.csv` has `label` in 1..6. Code uses 0..5. `semdefect.NUM_CLASSES == 6`,
  `semdefect.CLASS_NAMES` are the display names. The mapping is done ONCE in the data module.
- Dataset interface (workstream 1 provides, everyone consumes):
  `semdefect.data.CarinthiaDataset(csv_path, root, split_file=None, split="train", transform=None)`
  returning `(image_tensor[C,H,W] float32, label_int)`. Images are grayscale; the dataset
  replicates to 3 channels when `channels=3` (default, because DINOv2 / timm backbones expect RGB).
- Splits: `semdefect.data.splits.make_splits(csv_path, seed=42, val_frac=0.15, test_frac=0.15, min_stratify=20, out_json=None, near_duplicate_groups=None)` returns the split dict and, when `out_json` is given (keyword), writes a JSON with
  `{"train": [file_name...], "val": [...], "test": [...], "seed": int, "policy": str}`. Every
  training script takes `--split-file`. Never split inside a training script.
- Models: every model factory returns an `nn.Module` whose forward maps `[B,3,H,W] -> [B,6]` logits.
  Teacher: `semdefect.teacher.build_teacher(name="dinov2_vitb14", num_classes=6)`.
  Student: `semdefect.distill.build_student(name="efficientnet_b0"|"mobilevit_s", num_classes=6)`.
  Both resolve through timm; fallbacks for offline tests use `pretrained=False`.
- Metrics: use `semdefect.common.metrics.classification_report`. Report macro-F1 AND per-class F1 always.
- Seeds: call `seed_everything(cfg.seed)` first thing in every entry point.
- Configs: YAML under `configs/`, loaded with `yaml.safe_load`; CLI overrides with `--set key=value`.
- Results: every run writes `results/<run_name>/metrics.json` and `results/<run_name>/config.yaml`.
  Benchmark runs also write `results/<run_name>/bench.csv` with the columns in `docs/BENCH_PROTOCOL.md`.
- Tests: CPU-only, no network, no real data; use the `synthetic_root` / `synthetic_csv` fixtures from
  `tests/conftest.py`. Mark anything slow with `@pytest.mark.slow`, CUDA-only with `@pytest.mark.gpu`.
- Slurm: scripts live in `scripts/slurm/`, use account `ece_gy_9143_b-2026fa`, request one GPU, and are
  NOT submitted by any agent. They must `set -euo pipefail` and echo their config.
- No em dashes in any prose or docstring.

## Contracts added 2026-11-03 (council fix pack)

Single source of truth: `src/semdefect/common/paths.py`.

- Data root: `data.root` is the directory that CONTAINS `data/`; the CSV is `<root>/data/carinthia.csv` and
  `image_path` values are relative to the root. This matches the real Zenodo 10715190 archive. Real data
  lives in the git-ignored `data_real/carinthia/`. The legacy `data/` and `data_synthetic/` directories are
  never written by default code paths. The real CSV is semicolon-delimited; the reader accepts `;` and `,`.
  Entry points call `common.paths.check_data_root(csv, root)` before any compute.
- Splits: the tracked file `splits/carinthia_seed42.json` (not under any ignored data directory).
- Run-name chain: `results/teacher_dinov2_224/best.pt` (key `model`) feeds distill, bench and profile;
  `results/distill_effb0/best.pt` (key `student_state_dict`) feeds quant and bench; exports go to
  `results/export_effb0/`. A sweep writes `results/<run>/T<T>_a<alpha>/`.
- Checkpoints: load only through `common.checkpoint.load_state_strict`, which fails on any missing or
  unexpected key. When a checkpoint is given, build the model with `pretrained=False`.
- Metrics: `classification_report` returns `macro_f1_4` (classes 1, 3, 4, 6). Model selection uses val
  `macro_f1_4`; the accuracy target is judged on test `macro_f1_4` (docs/PLAN.md).
- Held-out test split: no default code path evaluates the test split. Test evaluation is an explicit
  opt-in, used once per frozen model for the final evaluation.
- Provenance: every training, export and benchmark run writes `results/<run>/provenance.json` through
  `common.provenance.write_provenance` (git commit and dirty state, Slurm job, versions, numerics flags,
  split and checkpoint sha256).
- Commits: never commit data, weights, ONNX or engines. Add result files one by one (JSON, CSV, YAML,
  logs); `git add -f results/<dir>/` would also pull in ignored `*.pt` files.
- Slurm: run `make slurm-prep` (creates `logs/`) before `sbatch`. Every `#SBATCH --partition` line is an
  UNVERIFIED placeholder until checked on a Greene login node.
