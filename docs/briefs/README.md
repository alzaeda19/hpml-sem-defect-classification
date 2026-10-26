# Workstream briefs

One brief per workstream. Each brief states existing status, dependencies, outputs, acceptance tests and
owner. Briefs are written by the workstream that owns them; `06_integration.md` is owned by both teammates.
The ownership map below mirrors `docs/CONVENTIONS.md`, which is authoritative if the two ever disagree.

| Brief | One line | Owner |
| --- | --- | --- |
| `01_data.md` | Carinthia download, verification (native size, counts, near-duplicates), 4 px right-edge crop, leakage-safe splits with the leave-k-out policy for classes 2 and 5 | Sharvin |
| `02_teacher.md` | DINOv2 ViT-B/14 fine-tune at 224 px on the committed split, FP32 profile on the A100 | Sharvin |
| `03_distill.md` | EfficientNet-B0 and MobileViT-S students, KD losses, distillation sweep over temperature and alpha | Zayed |
| `04_quant.md` | PTQ vs QAT on the best student, ONNX export, TensorRT INT8 engine with the ONNX Runtime CUDA EP fallback | Zayed (quant), Sharvin (export) |
| `05_bench.md` | Benchmark harness (images/sec, peak memory, p50/p99), `bench.csv` schema, roofline inputs | Zayed |
| `06_integration.md` | Contract tests, plan, Makefile, midpoint checkpoint template and PDF renderer | Both |

## Ownership map (paths)

| Workstream | Owns |
| --- | --- |
| 1 Data | `src/semdefect/data/`, `tests/test_data_*.py`, `scripts/verify_dataset.py`, `docs/DATASET_NOTES.md` |
| 2 Teacher | `src/semdefect/teacher/`, `tests/test_teacher_*.py`, `scripts/slurm/teacher_*.sbatch`, `configs/teacher*.yaml` |
| 3 Distill | `src/semdefect/distill/`, `tests/test_distill_*.py`, `scripts/slurm/distill_*.sbatch`, `configs/distill*.yaml` |
| 4 Quant/Export | `src/semdefect/quant/`, `tests/test_quant_*.py`, `scripts/slurm/quant_*.sbatch`, `docs/EXPORT_FEASIBILITY.md` |
| 5 Bench | `src/semdefect/bench/`, `tests/test_bench_*.py`, `scripts/slurm/bench_*.sbatch`, `docs/BENCH_PROTOCOL.md` |
| 6 Integration | `tests/test_integration_*.py`, `docs/PLAN.md`, `docs/midpoint_report_template.md`, `docs/briefs/`, `Makefile`, `scripts/make_midpoint_pdf.py`, `results/README.md` |
| Shared (frozen) | `src/semdefect/common/`, `src/semdefect/__init__.py`, `tests/conftest.py`, `pyproject.toml` (changes need a note in `docs/INTERFACE_REQUESTS.md`) |

Briefs 01 to 05 are written by their owners when the workstream lands; a missing file means the brief has not
been written yet, not that the workstream does not exist.
