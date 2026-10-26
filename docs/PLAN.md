# Project plan and milestone tracker

ECE-GY 9143 High Performance Machine Learning, NYU Tandon, Fall 2026.
Team: Al-Zayed Al-Hassan (aa13489) and Sharvin Gavad (sg9469).
Compute: NYU Greene HPC via cloud bursting, Slurm account `ece_gy_9143_b-2026fa`, one A100 planned,
20 to 40 A100-hours estimated for the whole project.

Status values used in this file: `Not started`, `In progress`, `Done`, `Blocked`.
Update this file whenever a milestone changes state. Every `Done` must point at evidence in the repo
(a committed file under `results/`, `docs/`, or `data/splits_*.json`).

Last updated: 2026-10-26. Nothing has been trained. No GPU run has happened. The repo scaffold was created
today.

## Deadline note

The official Midpoint Project Checkpoint is due **November 13, 2026, 11:59 PM** on Brightspace (the site
does not label the timezone; assume New York time and do not cut it close). It is a 2-page PDF worth 3% of
the grade and must contain: project title and team, milestones, completed milestones with actual results,
remaining bottlenecks, and specific contributions by each teammate. The final presentation must corroborate
the reported progress, so nothing goes into the checkpoint that is not backed by a committed results file.

This official date supersedes any earlier informal expectation that a checkpoint was wanted "in a few days".
No submission is made from any automated environment; a teammate uploads the reviewed PDF to Brightspace.

Known time conflict: HW3 is due October 28, 2026. Expect little project progress between Oct 26 and Oct 28.

## Milestone table

Dates and owners follow the proposal timeline. Owner is the person accountable; both teammates review.

| Date range | Milestone | Owner | Status |
| --- | --- | --- | --- |
| 2026-10-26 | Repo scaffold + dataset verification notes (`docs/DATASET_NOTES.md`) | Zayed | Done 2026-10-26 |
| Oct 20 to Nov 2 | Download Carinthia (Zenodo 10715190), run `scripts/verify_dataset.py`, record native pixel size, class counts, near-duplicate pairs | Sharvin | Not started |
| Oct 20 to Nov 2 | Leakage-safe splits committed (`data/splits_seed42.json`, right-edge 4 px crop in the loader) | Sharvin | Not started |
| Oct 20 to Nov 2 | Teacher fine-tune: DINOv2 ViT-B/14 at 224 px, one run, `results/teacher_fp32_224/metrics.json` | Sharvin | Not started |
| Oct 20 to Nov 2 | FP32 teacher profile on A100 (images/sec, peak memory, p50/p99 latency) in `results/teacher_fp32_224/bench.csv` | Sharvin | Not started |
| Nov 3 to Nov 16 | Distillation sweep: EfficientNet-B0 and MobileViT-S students, KD temperature and alpha, `results/distill_*/metrics.json` | Zayed | Not started |
| Nov 3 to Nov 16 | PTQ vs QAT on the best student (CPU first, then GPU), `results/quant_*/metrics.json` | Zayed | Not started |
| Nov 10 | Midpoint freeze: all numbers for the checkpoint are in committed results files | Both | Not started |
| Nov 13 | Midpoint Project Checkpoint PDF uploaded to Brightspace by a teammate | Both | Not started |
| Nov 17 to Nov 30 | Benchmark harness: throughput, latency, memory, roofline inputs, `docs/BENCH_PROTOCOL.md` | Zayed | Not started |
| Nov 17 to Nov 30 | Export: ONNX, TensorRT INT8 engine (or ONNX Runtime CUDA EP fallback), `docs/EXPORT_FEASIBILITY.md` | Sharvin | Not started |
| Dec 1 to Dec 7 | Resolution / FlashAttention sweep on an NFFA-Europe subset, roofline plot | Sharvin | Not started |
| Dec 8 to final | Demo, final report, presentation | Both | Not started |

## Targets (proposed, not achieved)

From the proposal, all measured on the same A100 against the FP32 teacher at 224 px:

- At least 10x images/sec.
- At least 4x lower peak GPU memory.
- No more than 1 point of macro-F1 lost.
- p99 latency target to be set after the first FP32 profile.

None of these has been measured. They are restated here so that no document in this repo presents them as
results.

## Path to the Nov 13 midpoint

To write an honest 2-page checkpoint, all of the following must be true by **November 10, 2026**, each with
the evidence path committed. Anything not true by Nov 10 is reported under "Remaining bottlenecks", not
under "Completed milestones".

| Must be true by Nov 10 | Evidence path | Owner |
| --- | --- | --- |
| Carinthia downloaded and verified: native pixel size, exact per-class counts, near-duplicate report | `docs/DATASET_NOTES.md` (updated), `results/verify_dataset/report.json` | Sharvin |
| Splits committed with the leave-k-out policy for classes 2 and 5 and the 4 px right-edge crop in the loader | `data/splits_seed42.json`, `src/semdefect/data/` | Sharvin |
| Teacher fine-tuned once at 224 px with macro-F1 (6-class and 4-class) and per-class F1 | `results/teacher_fp32_224/metrics.json`, `config.yaml` | Sharvin |
| FP32 teacher profile on A100 | `results/teacher_fp32_224/bench.csv` | Sharvin |
| At least one distilled student with the same metrics | `results/distill_effnetb0_t<T>_a<alpha>/metrics.json` | Zayed |
| PTQ vs QAT on that student, at least on CPU, labelled as CPU | `results/quant_ptq_cpu/metrics.json`, `results/quant_qat_cpu/metrics.json` | Zayed |
| `bench.csv` for teacher FP32 and student FP32 on the A100 | `results/teacher_fp32_224/bench.csv`, `results/distill_*/bench.csv` | Both |

Then, Nov 10 to Nov 12: fill `docs/midpoint_report_template.md` from those files only, render it with
`make midpoint-pdf`, both teammates review the PDF, one teammate uploads it.

## Decisions recorded

- Rare classes: option (a) from `docs/DATASET_NOTES.md`. Report macro-F1 over all six classes AND over the
  four well-populated classes (1, 3, 4, 6). The "no more than 1 point lost" target is judged on the four-class
  number. The six-class number is always reported next to it.
- Border leak: the data module removes the right 4 px of every image before any training or benchmarking.
  The midpoint report states this.
- NFFA-Europe: use the live record figures (25,430 images, 16.7 GB), not the proposal's (21,169, 13.6 GB), and
  download only one or two categories.

## Risks and fallbacks

| Risk | Fallback | Trigger |
| --- | --- | --- |
| TensorRT not available or INT8 calibration fails on Greene | Serve through ONNX Runtime CUDA execution provider; report it as such | Export blocked for more than two working days |
| DINOv2 weights cannot be downloaded from a compute node (no outbound network) | Pre-download on the login node into the timm / torch hub cache, point `TORCH_HOME` and `HF_HOME` at it in the sbatch script | First teacher job fails on download |
| Rare classes (8 and 4 images) make six-class macro-F1 noisy | Four-class macro-F1 companion metric is the headline for the accuracy target; six-class is still reported | Always on (decided) |
| NFFA-Europe is 16.7 GB and slow to fetch | Subset of two categories (for example Particles and Fibres) for the resolution sweep | Always on (decided) |
| Native Carinthia resolution is small (about 128 px) so the 224 px ViT baseline is already fast | Restate the throughput target after the first profile; explain where the gain comes from (model size vs token count) | After `verify_dataset.py` runs |
| A100 queue time on cloud bursting | Run PTQ, QAT and student training smoke tests on CPU first; keep GPU jobs short and resumable | Any job waits more than 12 hours |
| HW3 due Oct 28 | No project work expected Oct 26 to Oct 28; Nov 2 milestones may slip to Nov 5 and still leave time for Nov 10 | Known |
| Slurm partition in the sbatch scripts is unverified | Every `#SBATCH --partition=` line is a placeholder (`a100_1` in teacher_*.sbatch, `gpu` in the others). Candidate to verify, NOT a ready setting: the Oct 12, 2026 course email from Rishabh Narayan gave an Open OnDemand setting of partition `c12m85-a100-1`, GPUs 1, for when L4 is unavailable. OOD partition names may differ from what direct `sbatch` accepts. Before any job: on a Greene login node run `sinfo -o "%P %G %a"` and `sacctmgr show assoc user=$USER format=account,partition`, confirm that account `ece_gy_9143_b-2026fa` may submit to the chosen partition, then edit the five sbatch files | Before the first job |

## Contribution ledger

One table per teammate. Add a row for every concrete item with a path that a reviewer can open. These
tables feed the "Contributions by each teammate" section of the midpoint report and the final presentation.

### Al-Zayed Al-Hassan (aa13489)

| Date | Item | Evidence path | Status |
| --- | --- | --- | --- |
| 2026-10-26 | Repo scaffold: package layout, `pyproject.toml`, `requirements.txt`, `.gitignore` | `pyproject.toml`, `src/semdefect/__init__.py` | Done |
| 2026-10-26 | Shared `common/` package: metrics, seeding, synthetic Carinthia generator, tests | `src/semdefect/common/`, `tests/test_common_*.py` | Done |
| 2026-10-26 | Conventions and ownership map | `docs/CONVENTIONS.md` | Done |
| 2026-10-26 | Dataset verification notes (Zenodo and B2SHARE records checked, border leak and rare-class issues flagged) | `docs/DATASET_NOTES.md` | Done |
| 2026-10-26 | Plan, midpoint template, PDF renderer, Makefile, integration contract tests | `docs/PLAN.md`, `docs/midpoint_report_template.md`, `scripts/make_midpoint_pdf.py`, `Makefile`, `tests/test_integration_contracts.py` | Done |
| | Distillation sweep | `results/distill_*/` | Not started |
| | PTQ vs QAT | `results/quant_*/` | Not started |
| | Benchmark harness | `src/semdefect/bench/`, `docs/BENCH_PROTOCOL.md` | Not started |

### Sharvin Gavad (sg9469)

| Date | Item | Evidence path | Status |
| --- | --- | --- | --- |
| | Carinthia download and `scripts/verify_dataset.py` run | `results/verify_dataset/report.json` | Not started |
| | Data module and committed splits | `src/semdefect/data/`, `data/splits_seed42.json` | Not started |
| | Teacher fine-tune at 224 px | `results/teacher_fp32_224/metrics.json` | Not started |
| | FP32 teacher profile on A100 | `results/teacher_fp32_224/bench.csv` | Not started |
| | ONNX / TensorRT export | `src/semdefect/quant/`, `docs/EXPORT_FEASIBILITY.md` | Not started |
| | NFFA-Europe resolution sweep and roofline | `results/nffa_*/` | Not started |

## How to update this file

1. Change a milestone's status the day it changes; `Done` requires the evidence path to exist in git.
2. Add ledger rows as work lands; never backdate.
3. Keep the "Targets" section labelled "proposed" until a committed `bench.csv` and `metrics.json` pair shows
   a target met on the A100.
