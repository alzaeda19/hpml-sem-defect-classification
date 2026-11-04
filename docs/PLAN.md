# Project plan and milestone tracker

ECE-GY 9143 High Performance Machine Learning, NYU Tandon, Fall 2026.
Team: Al-Zayed Al-Hassan (aa13489) and Sharvin Gavad (sg9469).
Compute: NYU Greene HPC via cloud bursting, Slurm account `ece_gy_9143_b-2026fa`, one A100 planned,
20 to 40 A100-hours estimated for the whole project.

Status values used in this file: `Not started`, `In progress`, `Done`, `Blocked`.
Update this file whenever a milestone changes state. Every `Done` must point at evidence in the repo
(a committed file under `results/`, `docs/`, or `data/splits_*.json`).

Last updated: 2026-11-03. Nothing has been trained on real data. No GPU run has happened; Greene GPU access is
unverified. The real Carinthia archive was downloaded and checksum-verified on 2026-11-03 (see STATUS.md).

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
| Oct 20 to Nov 2 | Leakage-safe splits committed (`splits/carinthia_seed42.json`, right-edge 4 px crop in the loader) | Sharvin (planned) | Done 2026-11-03 in Zayed's AI-assisted session (see STATUS.md) |
| Oct 20 to Nov 2 | Teacher fine-tune: DINOv2 ViT-B/14 at 224 px, one run, `results/teacher_dinov2_224/metrics.json` (val only; test held out) | Sharvin | Not started (needs verified GPU access) |
| Oct 20 to Nov 2 | FP32 teacher benchmark on A100 (images/sec, memory on a declared scope, p50/p99) in `results/bench_teacher_dinov2_224/bench.csv` | Sharvin | Not started (needs verified GPU access) |
| Nov 3 to Nov 16 | Distillation: EfficientNet-B0 KD (T=4, alpha=0.7) plus a CE-only student, then a reduced sweep; `results/distill_effb0/metrics.json`, `results/distill_effb0/T<T>_a<alpha>/` | Zayed | Not started (needs the teacher) |
| Nov 3 to Nov 16 | PTQ vs trained QAT on the student with a matched FP32 control (CPU accuracy first, then engines on GPU), `results/export_effb0/` | Zayed | Not started (needs the student) |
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
| Carinthia downloaded and verified: native pixel size, exact per-class counts, near-duplicate report | `docs/DATASET_NOTES.md` (updated), `results/real_data_2026-11-03/verify_report.json` | Planned owner Sharvin; done 2026-11-03 in Zayed's AI-assisted session instead (see STATUS.md) |
| Splits committed with the leave-k-out policy for classes 2 and 5 and the 4 px right-edge crop in the loader | `splits/carinthia_seed42.json`, `src/semdefect/data/` | Planned owner Sharvin; done 2026-11-03 in Zayed's AI-assisted session instead (see STATUS.md) |
| Teacher fine-tuned once at 224 px with val macro-F1 (6-class and 4-class) and per-class F1 | `results/teacher_dinov2_224/metrics.json`, `config.yaml`, `provenance.json` | Sharvin |
| FP32 teacher benchmark on A100 | `results/bench_teacher_dinov2_224/bench.csv`, `bench_meta.json` | Sharvin |
| At least one distilled student with the same metrics | `results/distill_effb0/metrics.json` | Zayed |
| PTQ vs trained QAT on that student with a matched FP32 control, at least on CPU, labelled as CPU | `results/export_effb0/` (labels `ptq_calibrated`, `qat_trained`) | Zayed |
| `bench.csv` for teacher FP32 and student FP32 on the A100 | `results/bench_teacher_dinov2_224/bench.csv`, `results/bench_student_effb0/bench.csv` | Both |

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
- 2026-11-03 (Zayed): GPU budget stop point. Stop and reassess at 25 A100-hours used (the estimated need is
  12 to 20 A100-hours; the course allowance is 20 to 40). Estimates only; no hours are approved or spent.
- 2026-11-03: model selection uses val four-class macro-F1; the test split is held out and opened only by an
  explicit final evaluation (`--eval-test`). A best epoch equal to the last epoch is valid.
- 2026-11-03: PTQ vs QAT is judged as trained QAT against matched PTQ, with an FP32 control trained for the
  same steps as context. QAT is not required to exceed FP32.

## Risks and fallbacks

| Risk | Fallback | Trigger |
| --- | --- | --- |
| TensorRT not available or INT8 calibration fails on Greene | Serve through ONNX Runtime CUDA execution provider; report it as such | Export blocked for more than two working days |
| DINOv2 weights cannot be downloaded from a compute node (no outbound network) | Pre-download on the login node into the timm / torch hub cache, point `TORCH_HOME` and `HF_HOME` at it in the sbatch script | First teacher job fails on download |
| Rare classes (8 and 4 images) make six-class macro-F1 noisy | Four-class macro-F1 companion metric is the headline for the accuracy target; six-class is still reported | Always on (decided) |
| NFFA-Europe is 16.7 GB and slow to fetch | Subset of two categories (for example Particles and Fibres) for the resolution sweep | Always on (decided) |
| Native resolution (measured 2026-11-03: every image is 480 x 480 grayscale) | The "about 128 px" worry does not apply. 224 px is a 2.1x downsample; a 448 or 518 px teacher row is a candidate for the final. Restate the throughput target after the first profile | Resolved for size; revisit after the teacher profile |
| Class imbalance (measured 2026-11-03: class 3 is 4,008 of 4,591, 87.3%; c1 55, c2 8, c4 289, c5 4, c6 227) | Accuracy and six-class macro-F1 are dominated by class 3; four-class macro-F1 stays the headline, and val has only 8 c1 and 34 c6 images, so per-class F1 for c1 is coarse | Always on |
| A100 queue time on cloud bursting | Run PTQ, QAT and student training smoke tests on CPU first; keep GPU jobs short and resumable | Any job waits more than 12 hours |
| HW3 due Oct 28 | No project work expected Oct 26 to Oct 28; Nov 2 milestones may slip to Nov 5 and still leave time for Nov 10 | Known |
| Slurm partition in the sbatch scripts is unverified | Every `#SBATCH --partition=` line is a deliberate placeholder (`UNVERIFIED_SET_ME`) that sbatch rejects until a verified partition is set. As of 2026-11-03 no Greene access, partition, account association, module or container has been verified, and no SSH has been run from any assistant session. Candidate to verify, NOT a ready setting: the Oct 12, 2026 course email from Rishabh Narayan gave an Open OnDemand setting of partition `c12m85-a100-1`, GPUs 1, for when L4 is unavailable. OOD partition names may differ from what direct `sbatch` accepts. Before any job: on a Greene login node run `sinfo -o "%P %G %a"` and `sacctmgr show assoc user=$USER format=account,partition`, confirm that account `ece_gy_9143_b-2026fa` may submit to the chosen partition, then edit the six sbatch files | Before the first job |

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
| 2026-11-03 | Synthetic CPU end-to-end run, three integration fixes and regression tests, reproduction script, midpoint draft (AI-assisted) | `results/synthetic_cpu_2026-11-03/`, `scripts/run_synthetic_smoke.sh`, `tests/test_integration_cli_regressions.py` | Done |
| 2026-11-03 | Three-reviewer council (Opus 5.5) and the fix pack it produced: data roots, checkpoint chain, strict loading, four-class selection, held-out test, provenance, quant and bench fail-closed (AI-assisted, coordinated by Zayed) | `docs/CONVENTIONS.md`, `src/semdefect/common/`, see STATUS.md | Done (see STATUS.md for test evidence) |
| 2026-11-03 | Real Carinthia archive downloaded, checksum-verified, measured, split (AI-assisted) | `results/real_data_2026-11-03/`, `splits/carinthia_seed42.json`, `docs/DATASET_NOTES.md` | Done |
| | Distillation (KD + CE-only, then reduced sweep) | `results/distill_effb0/` | Not started |
| | PTQ vs trained QAT with matched FP32 control on the real student | `results/export_effb0/` | Not started |
| | Benchmark runs on the A100 (harness code exists; no GPU run yet) | `results/bench_*/` | Not started |

### Sharvin Gavad (sg9469)

| Date | Item | Evidence path | Status |
| --- | --- | --- | --- |
| 2026-10-14 | Ranked project-ideas document (byline @Sharvin) whose top pick became the project | `HPML_Project_Ideas_Ranked.pdf` (shared with Zayed Oct 14; not yet committed to the repo) | Done |
| | Carinthia download and `scripts/verify_dataset.py` run | `results/real_data_2026-11-03/` | Done 2026-11-03 in Zayed's session instead; not Sharvin's contribution (team to agree the reassignment) |
| | Committed splits from the real data | `splits/carinthia_seed42.json` | Done 2026-11-03 in Zayed's session instead; not Sharvin's contribution (team to agree the reassignment) |
| | Teacher fine-tune at 224 px | `results/teacher_dinov2_224/metrics.json` | Not started |
| | FP32 teacher benchmark on A100 | `results/bench_teacher_dinov2_224/bench.csv` | Not started |
| | ONNX / TensorRT export | `src/semdefect/quant/`, `docs/EXPORT_FEASIBILITY.md` | Not started |
| | NFFA-Europe resolution sweep and roofline | `results/nffa_*/` | Not started |

## How to update this file

1. Change a milestone's status the day it changes; `Done` requires the evidence path to exist in git.
2. Add ledger rows as work lands; never backdate.
3. Keep the "Targets" section labelled "proposed" until a committed `bench.csv` and `metrics.json` pair shows
   a target met on the A100.
