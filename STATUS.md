# STATUS (checkpoint 7, 2026-11-03 22:10 ET)

Project: Fast, lightweight SEM defect classification (ECE-GY 9143 HPML, Fall 2026).
Team: Al-Zayed Al-Hassan (aa13489), Sharvin Gavad (sg9469).
No real-data model has been trained beyond 1-epoch CPU smoke runs. Nothing has been submitted, pushed, or launched
on Greene. Greene GPU access is UNVERIFIED (no SSH was run from any assistant session; all Slurm partitions are
`UNVERIFIED_SET_ME` placeholders). All GPU and TensorRT paths are written but unexecuted.

## 2026-11-03 evening: council fix pack and real data (latest; supersedes conflicting notes below)

Executed by three parallel agents (each self-reported "You are powered by the model named Opus 5.5. The exact
model ID is claude-opus-5-5.") with disjoint file ownership, plus a coordinator, on top of df80080. Coordinator
foundation commit 0140218; integration commit follows it.

**Real data (public Zenodo 10715190, CC BY 4.0).** `data.zip` 133,840,870 bytes, md5
457011cf9063e5a49751f33ea468309d (matches the Zenodo record), sha256
02436de8c2d6b0c7eabdcdcf133ab5f17e59a0e3de56ebffc4cb6b2acb771490. Archive inspected before extraction (4,594
entries, no absolute or `..` paths, no symlinks); extracted to the git-ignored `data_real/carinthia/`. Existing
`data/` and `data_synthetic/` untouched. Measured (`results/real_data_2026-11-03/`):

| Fact | Measured value |
| --- | --- |
| Rows / missing files | 4,591 / 0; no byte-identical files |
| Class counts | c1 55, c2 8, c3 4,008 (87.3%), c4 289, c5 4, c6 227 (class 3 is the majority, not class 6) |
| Image format | every image 480 x 480, mode L; mean 31,850 bytes |
| CSV | semicolon-delimited, CRLF; the old comma-only reader could not parse it (fixed) |
| Right-border width | c1 3 px x54, 2 px x1; c2 3 px x8; c3 3 px x4,008; c4 3 px x288, 1 px x1; c5 3 px x4; c6 2 px x213, 3 px x14 |
| Near-duplicates | coarse dhash8 (Hamming <= 2) gave 139,778 pairs chaining into a 3,123-image group: judged invalid on these low-texture images (pair correlation median 0.79 vs 0.46 random; montages show different particles). Two-stage detector (high-pass r >= 0.6, full-res r >= 0.975): 1 verified pair (same c4 pit), placed in train. The 0.975 threshold rests on the agent's visual check of 9 thumbnails; recall not measured |
| Split (seed 42), train/val/test | c1 39/8/8, c2 6/1/1, c3 2,806/601/601, c4 203/43/43, c5 2/1/1, c6 159/34/34; totals 3,215/688/688; `splits/carinthia_seed42.json` sha256 4431a284...b05d |
| Leak probe (train only, 3,215 images, 1,000 bootstraps) | class 6 vs rest AUC: right strip after crop 0.993 [0.987, 0.997], left control 0.986 [0.971, 0.997], right minus left +0.007 [-0.005, +0.022]: no evidence of border-specific leakage from this probe, NOT proof of none (headroom is small because class 6 is separable from any edge). Positive control (uncropped right strip) 1.000. Bottom strip 1.000, +0.014 [+0.003, +0.028] over left: flagged by the probe's rule; likely content (framing artifact), to check with saliency after training |

The test split has not been read by any model or probe.

**Fix pack (all items from the council, now implemented with regression tests):** semicolon CSV reader; one data
root convention (`root` contains `data/`) in every config and script with a fail-fast `check_data_root`; tracked
split path `splits/`; canonical run-name chain (`results/teacher_dinov2_224/` -> `results/distill_effb0/` ->
`results/export_effb0/` -> `results/bench_*/`); strict checkpoint loading everywhere (`load_state_strict`, fails
on any key mismatch, `pretrained=False` with a checkpoint; KD refuses to run without a teacher checkpoint); quant
export uses eval transforms and a seeded, class-stratified, train-only calibration list; explicit labels
`ptq_calibrated` (0 steps) vs `qat_trained` (N steps) plus a matched `fp32_control`; engines `.engine` at bs64 and
bs1; bench exits 2 on missing inputs, checkpoint mismatch or a GPU provider that falls back to CPU, and 3 when
every row fails; real-image parity is primary (noise parity only as a labelled secondary diagnostic); benchmark
numerics flags (no deterministic cuDNN, explicit TF32 on/off) recorded; `memory_scope` column
(`torch_allocator` / `nvml_process` / `not_measured_cpu`) so the 4x memory target is judged on one declared
scope; `macro_f1_4` computed in code and used for selection; test split evaluated only with `--eval-test`;
`provenance.json` per run; Makefile `verify-data`, `splits`, `slurm-prep` fixed; all partitions
`UNVERIFIED_SET_ME`.

**Tests and smoke.** Full suite: see the integration commit message for the final count (178 tests at
integration time). Default-path smoke on the REAL data (`results/smoke_default_paths_2026-11-03/`, tiny
random-init models, 1 epoch, CPU, val only, integration check NOT a result): teacher CLI with config defaults
-> distill with strict teacher load -> fp32 ONNX export -> eager and ORT CPU bench rows; real-image parity
passed on 64 val images (max abs diff 1.9e-6, top-1 100%); KD without a teacher checkpoint refused; missing
checkpoint and CUDA-provider-on-CPU both exit 2.

**Still unverified or open:** Greene access, partitions, modules, container; every GPU, TensorRT, NVML and
CUDA-QAT path; DINOv2 pretrained weights (not downloaded); near-duplicate detector recall; leak-probe headroom.
Cosmetic: the provider-mismatch error prints `device=cpu` when `--device cuda` was requested on a CPU box.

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
`scripts/parity_check.py`). Resolved 2026-11-03: real-image parity is now the harness's primary parity.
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
