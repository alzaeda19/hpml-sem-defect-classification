# STATUS (checkpoint 6, 2026-11-03 21:05 ET)

Project: Fast, lightweight SEM defect classification (ECE-GY 9143 HPML, Fall 2026).
Team: Al-Zayed Al-Hassan (aa13489), Sharvin Gavad (sg9469).
Nothing has been trained, submitted, pushed, or launched on Greene. All GPU work is written but unexecuted.

## Verified facts (not from the proposal)

| Item | State | Evidence |
| --- | --- | --- |
| Carinthia: 4,591 JPEG, labels 1..6, class 2 = 8 images, class 5 = 4, class 6 = no-defect majority, right-edge border width leaks the label (3 px vs 2 px), no wafer metadata, CC BY 4.0, data.zip 133.8 MB | Verified from the Zenodo record and its HTML | `docs/DATASET_NOTES.md` |
| Carinthia native pixel size | Unverified until data.zip is downloaded; `scripts/verify_dataset.py` measures it | `docs/DATASET_NOTES.md` |
| NFFA-Europe live record is 25,430 images / 16.7 GB (proposal said 21,169 / 13.6 GB) | Verified, flagged | `docs/DATASET_NOTES.md` |
| Citations: ASMC 2025 confirmed via DOI 10.1109/ASMC64512.2025.11010396; One-for-All is NeurIPS 2023 main track | Verified | `docs/DATASET_NOTES.md` |
| Midpoint checkpoint: Nov 13, 2026 11:59 PM, 2-page PDF, 3% of grade, per-teammate contributions; HW3 due Oct 28 | Reported by Zayed from Brightspace | `docs/PLAN.md` |

## Workstreams (six parallel subagents, launched 10:43 ET, disjoint file ownership per docs/CONVENTIONS.md)

| WS | Scope | State at 11:20 ET | Brief | Code and tests on disk |
| --- | --- | --- | --- | --- |
| 1 | Data, splits, verification | completed, final report received 11:28 ET | `docs/briefs/01_data.md` | `src/semdefect/data/{dataset,splits}.py`, `scripts/verify_dataset.py`, 13 tests passing |
| 2 | Teacher baseline, profiling | completed, final report received 11:30 ET | `docs/briefs/02_teacher.md` | `src/semdefect/teacher/{model,train,profile}.py`, `configs/teacher_*.yaml`, 2 sbatch, 13 tests passing |
| 3 | Distillation | completed, final report received 11:36 ET (after a resume message; it had been waiting on a background run that already finished at 11:09) | `docs/briefs/03_distill.md` | `src/semdefect/distill/{student,losses,train}.py`, `configs/distill_*.yaml`, 1 sbatch, 21 tests passing |
| 4 | PTQ / QAT / export feasibility | completed, final report received 11:24 ET | `docs/briefs/04_quant.md` | `src/semdefect/quant/{qat,ptq,export}.py`, `docs/EXPORT_FEASIBILITY.md`, 1 sbatch, 10 tests passing (3 qat + 3 ptq + 4 export) |
| 5 | Benchmark harness, roofline | completed, final report received 11:28 ET | `docs/briefs/05_bench.md` | `src/semdefect/bench/{backends,harness,roofline}.py`, `docs/BENCH_PROTOCOL.md`, 2 sbatch, 22 tests passing (5 harness + 8 backends + 9 roofline) |
| 6 | Integration, plan, midpoint template | completed, final report received 11:06 ET | `docs/briefs/06_integration.md` | `docs/PLAN.md`, `docs/midpoint_report_template.md`, `scripts/make_midpoint_pdf.py`, `Makefile`, 14 contract tests passing |

"Running" is the harness state; it means the agent has not yet sent its final report. Every file listed above
exists on disk and its tests were executed by the integrator (see below), so the work is real even where the
report is pending. The panel label "Stopped" seen earlier did not match the harness state at any check (10:47,
10:56, 10:59, 11:20).

## Tests (executed by the integrator, CPU only, OMP_NUM_THREADS=1)

| Run | Result | Log |
| --- | --- | --- |
| Per-file, 150 s cap each, 11:00 to 11:05 ET | 15 of 17 files passed; `tests/test_bench_backends.py` and `tests/test_bench_harness.py` failed at collection with RecursionError from a lazy `__getattr__` in `src/semdefect/bench/__init__.py` | `results/test_log_2026-10-26.txt` |
| Re-run of those two files at 11:12 after workstream 5 replaced the `from . import harness` with `importlib.import_module` | both pass | this file |
| Full suite, single run, 900 s cap, 11:15 ET | 100 passed, exit code 0, about 2 minutes | `results/full_suite_2026-10-26.txt` |
| Earlier full-suite attempt at 10:53 | killed at 300 s: six agents were running pytest and building models on the same 2-core box concurrently; diagnosed as contention, not a test failure | STATUS checkpoint 1 |

Skips: none reported. GPU-marked tests: none exist yet (all GPU paths are exercised only on Greene).
Known deprecation warnings: torch.ao.quantization is deprecated in favor of torchao (PyTorch 2.14); recorded in `docs/EXPORT_FEASIBILITY.md` as a migration risk.

## Integration notes

- Closed 11:25 ET: CONVENTIONS.md now states the real `make_splits` keyword signature from `data/splits.py`.
- Closed 11:25 ET: `reportlab` declared in pyproject.toml under a new `report` extra and in `dev`
  (`scripts/make_midpoint_pdf.py` imports it). Nothing installed or downloaded for this; pyproject parses.
  Checks run for these two edits only: `tests/test_integration_contracts.py` + `tests/test_data_splits.py`: 21 passed.
- `results/` is git-ignored except README and the two test logs, which are force-added as evidence.

## Agent narrative reports

| WS | Final report | Notable content |
| --- | --- | --- |
| 6 | received 11:06 ET | midpoint template renders to exactly 2 pages; contract test (b) skips when a sibling import is mid-write |
| 4 | received 11:24 ET | on this CPU box: FX QAT and PTQ work with fbgemm/x86 (qnnpack fails on random nets; qconfig v1 fails in convert); fake-quant export gives 164 Q + 164 DQ nodes with ORT parity to 1e-10; ORT needs 0-d Q/DQ scales (handled); timm resnet18 `zero_init_last` makes fused per-channel scales nan on untrained nets (tests disable it). Not possible here: TensorRT engine, GPU INT8 latency, ORT CUDA/TRT EP, calibration cache, real accuracy numbers |
| 1 | received 11:28 ET | rare-class split policy implemented as 6/1/1 for the 8-image class and 2/1/1 for the 4-image class (differs from the k=1 wording in DATASET_NOTES; one line to change); border detection uses pixel <= 16 because JPEG ringing leaves border values up to about 7; cross-class near-duplicate groups assigned by majority label and counted in the verify report; appended a notes section to DATASET_NOTES.md |
| 2 | received 11:30 ET | dinov2_vitb14 resolves to timm vit_base_patch14_dinov2 and builds offline; sbatch scripts set HF_HOME and HF_HUB_OFFLINE=1 (pre-download DINOv2 on a Greene login node first); partition name a100_1 and module lines are placeholders; `python -m semdefect...` needs PYTHONPATH=src or `pip install -e .` |
| 5 | received 11:28 ET | bench __init__ recursion fixed with importlib; on this 2-core box OMP_NUM_THREADS=1 matters (two spinning threads make a resnet18 forward about 30x slower); TensorRTRunner only exercised through its NotAvailable path; fvcore/thop branches written but unverified (hook counter ran) |
| 3 | received 11:36 ET | no MAC counts here (fvcore/thop not installed; install fvcore on the cluster); teacher checkpoint loader accepts raw or nested state dicts (strict=False), add a key in _build_teacher_from_cfg if WS2 differs; CLI train transform is a placeholder to swap for WS1 transforms; could not capture a clean "N passed in Xs" line because the box was loaded (load average above 10) and pyproject addopts already carries -q, but the integrator's log shows 21 passed |

## Pending work (in order)

1. Receive the final reports from workstreams 1 to 5; rerun the full suite; commit; re-sync to the Mac.
2. Lead: update CONVENTIONS.md for the make_splits signature; add reportlab to the dev extra.
3. Team decisions for `docs/PLAN.md`: rare-class metric policy; who downloads data.zip to Greene scratch and runs
   `scripts/verify_dataset.py` (fills native image size and class counts in DATASET_NOTES).
4. On Greene (human action): pre-download DINOv2 weights on a login node; `sbatch scripts/slurm/teacher_finetune.sbatch`;
   then `teacher_profile.sbatch`. These are the first two rows of the midpoint results table.

## 2026-11-03 session: synthetic CPU end-to-end run and midpoint draft

Reconciled against the Mac at c2bf7c4 (git bundle, fast-forward; identical trees). Then the whole pipeline was
run on CPU with SYNTHETIC data (582 images, 64 px, Carinthia imbalance pattern incl. 8 and 4 image classes).
Everything is reproducible with `bash scripts/run_synthetic_smoke.sh`, which writes only under an isolated
`data_synthetic/` root (git-ignored) and refuses to run if that root exists without its own marker file or if it
is pointed at `data/` (both guards verified with sentinel files, which survived untouched). The evidence folder
`results/synthetic_cpu_2026-11-03/` holds the scripted rerun (279 s wall), force-added (no .pt / .onnx).
Nothing real-data, GPU, Slurm, network or push.

| Step | Result (SYNTHETIC, CPU, 1 thread) | Evidence |
| --- | --- | --- |
| verify_dataset + splits | 582 rows, 64x64 L, border widths 3 px / 2 px by class as designed, 0 near-duplicates; split 406/88/88 | `02_verify_dataset.log`, `03_splits.log` |
| teacher (resnet18 stand-in, 4 epochs, 63 s) | val macro-F1(6) 0.635, macro-F1(4) 0.952, acc 0.955; classes 2 and 5 at F1 0 | `artifacts/teacher_synth_resnet18_64/metrics.json` |
| KD into EfficientNet-B0 (4 epochs, 58 s) | val macro-F1(6) 0.504 (drop 13.1 pts vs teacher), macro-F1(4) 0.756 | `artifacts/distill_synth_effb0_64/metrics.json` |
| quant smoke (26 s) | test: FP32 0.495 / PTQ(fbgemm, minmax, 128 imgs) 0.132 / fake-quant QAT (+26 steps) 0.540 macro-F1(6); Q/DQ ONNX 164 Q + 164 DQ, legacy exporter, ORT parity ok | `artifacts/quant_synth_effb0_64/quant_smoke.json` |
| bench bs 32 (eager / compile / ORT fp32 / ORT Q/DQ) | student 311 / 443 / 847 / 193 img/s; teacher eager 303 img/s (the first manual run gave 284 / 396 / 694 / 155 and 226: about 20% run-to-run CPU variance on the shared box) | `artifacts/bench_synth_*/bench.csv` |
| roofline | resnet18@64 0.296 GFLOPs, eff-b0@64 0.064 GFLOPs (intensity 5.8 vs 2.0), DINOv2 ViT-B/14@224 46.3 GFLOPs, 85.7M params | `roofline_counts.json`, `09_roofline.log` |
| profiler CLI | runs on CPU, prints the nsys command | `10_teacher_profile.log` |
| full test suite | 103 passed in 28 s (3 new regression tests for the fixes below) | `11_full_suite.txt`, `tests/test_integration_cli_regressions.py` |

Bugs found and fixed by the run (all three would have broken the first real run on Greene):
1. `teacher/train.py`: CLI transforms lacked ToTensor (dataset yields PIL) -> TypeError on first batch. Now delegates to `semdefect.data.build_transforms`.
2. `distill/train.py`: same class of bug (tensor-only v2 transforms) -> now uses `semdefect.data.build_transforms`.
3. `bench/harness.py` `load_model`: did not know the `student_state_dict` key written by `distill/train.py`, so student benches ran on random weights (missing=311). Fixed.
Protocol flaw found, not yet fixed in the harness: its parity check uses N(0,1) input. On that input this BatchNorm
network emits |logit| up to 16,189 and ONNX Runtime / torch.compile differ from eager by 6.5% / 8.7% relative with
96.9% top-1 agreement, so the harness check is uninformative (not a tolerance detail). On 32 real test images both
backends match eager to 3e-4 abs (1.7e-6 rel) with 100% top-1 (`08_parity_check.log`, produced by the new
`scripts/parity_check.py`). The harness should take a real-image loader for parity; pending.
Regression coverage: `tests/test_integration_cli_regressions.py` (teacher CLI on PIL data, distill CLI on PIL data,
bench loader on `student_state_dict`); the teacher test was verified to fail against the pre-fix code.

Midpoint draft: `docs/midpoint_report_draft_2026-11-03.md`, rendered to 2 pages at
`results/synthetic_cpu_2026-11-03/midpoint_draft_2026-11-03.pdf`. Only synthetic/CPU numbers, every cell cites a
path. Sharvin's section cites only direct evidence: `HPML_Project_Ideas_Ranked.pdf` (byline @Sharvin, dated
Oct 14, 2026, provided to Zayed that day), whose top pick became the project; no co-authorship claim is made and
no commits exist yet. Rare-class metric policy is recorded as decided in `docs/PLAN.md` (six- and four-class
macro-F1, target judged on four). Not submitted. Open team items before Nov 13: real data download and
verification on Greene, partition check, teacher fine-tune, AI-assistance disclosure per course policy.

## Greene partition (candidate to verify, not a ready setting)

All `#SBATCH --partition=` lines are placeholders (`a100_1` in teacher_*.sbatch, `gpu` elsewhere). The Oct 12, 2026
course email from Rishabh Narayan gave an Open OnDemand setting of partition `c12m85-a100-1`, GPUs 1, for when L4
is unavailable. OOD names may differ from what direct `sbatch` accepts. Verify on a login node with
`sinfo -o "%P %G %a"` and `sacctmgr show assoc user=$USER format=account,partition` before any job (see PLAN.md risks).

## Blockers and limitations

- No GPU, no TensorRT, no Hugging Face network here. TensorRT runner and INT8 engine build are untested by construction.
- Carinthia native image size unknown until download (not done here by instruction). The 10x throughput target may need
  revisiting if images are small (see DATASET_NOTES consequence 4).
- No wafer or lot ids in Carinthia; near-duplicate hashing in `scripts/verify_dataset.py` is the leakage control.
