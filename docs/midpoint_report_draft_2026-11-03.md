<!--
DRAFT of the Midpoint Project Checkpoint, revised 2026-11-03 evening from committed results only.
Due November 13, 2026, 11:59 PM on Brightspace. 2-page PDF.
Render: python3 scripts/make_midpoint_pdf.py --input docs/midpoint_report_draft_2026-11-03.md --output <pdf>
NOT submitted. A teammate reviews and uploads. No automated environment submits anything.
Before submitting: confirm the AI-assistance wording against the course policy; pin the freeze commit hash;
replace the Sharvin section with whatever both teammates agree is evidenced at the freeze.
Device column: no row is GPU. Real-data rows are dataset measurements, not model results.
-->

# Fast, lightweight SEM defect classification for inline wafer inspection

**Midpoint Project Checkpoint, ECE-GY 9143 HPML, NYU Tandon, Fall 2026.** Team: Al-Zayed Al-Hassan (aa13489), Sharvin Gavad (sg9469). Repo: github.com/alzaeda19/hpml-sem-defect-classification. Compute: Greene HPC, account ece_gy_9143_b-2026fa; GPU access not yet verified, no GPU job run. AI assistance: code, analyses and this draft were produced with an AI coding assistant directed by Zayed; the team is responsible for every result (wording to confirm against the course policy).

**Goal.** Compress an FP32 DINOv2 ViT-B/14 teacher fine-tuned on the Carinthia SEM defect dataset into a small INT8 student (EfficientNet-B0) via knowledge distillation (KD) and quantization-aware training (QAT), serve it through TensorRT (fallback: ONNX Runtime CUDA), and explain every gain. Proposed targets, not achieved: at least 10x images/sec, at least 4x lower peak GPU memory on one declared memory scope, at most 1 point four-class macro-F1 drop, same A100.

## Milestones

| Dates | Milestone | Owner | Status |
| --- | --- | --- | --- |
| Oct 26 to Nov 3 | Pipeline built and exercised on CPU with synthetic data; review fix pack (strict loading, held-out test, fail-closed bench) | Zayed | Done (CPU) |
| Nov 3 | Real Carinthia archive downloaded, checksum-verified, measured, split, leak probe | planned Sharvin; done in Zayed's session | Done |
| Nov 4 to 9 | Verify Greene access; DINOv2 teacher at 224 px, then KD and CE-only students (val only) | Sharvin (teacher), Zayed (KD) | Not started |
| Nov 10 to final | PTQ vs trained QAT with matched FP32 control; A100 benchmarks; TensorRT export; report | Both | Not started |

## Completed milestones and actual results

**Real dataset verified (done; no real-data model results yet).** Public Zenodo 10715190 `data.zip`: 133,840,870 bytes, md5 matches the record, sha256 recorded. 4,591 grayscale 480 x 480 JPEGs, 0 missing. Measured classes: c1 55, c2 8, c3 4,008 (87.3%), c4 289, c5 4, c6 (no defect) 227, so class 3, not class 6, is the majority. The right-edge black border is 3 px on defect classes and 2 px on 213 of 227 no-defect images (16 exceptions overall); the loader crops 4 px. Seed-42 split (train/val/test): 3,215/688/688, with classes 2 and 5 at 6/1/1 and 2/1/1, so each has one test image and its F1 is a single-image outcome; the accuracy target is judged on four-class macro-F1 (classes 1, 3, 4, 6). A coarse 8x8 perceptual-hash near-duplicate check chained 3,123 images into one group and was rejected as invalid on these low-texture images; a two-stage pixel-correlation detector found 1 duplicate pair (kept in train). A linear probe on edge strips (train split only) found no evidence of border-specific leakage after the crop (class 6 vs rest AUC 0.993 right strip vs 0.986 left control; difference +0.007, 95% CI -0.005 to +0.022), which is not proof of absence; the uncropped positive control scores 1.000. The test split has not been read by any model.

**Pipeline and review fix pack (done; CPU).** Data loader and splits, teacher fine-tune, KD, PTQ and trained QAT with Q/DQ ONNX export, benchmark harness (eager, torch.compile, ONNX Runtime; TensorRT runner written, never executed) and roofline counter, with 178 passing CPU tests. A three-reviewer audit found defects that would have broken or corrupted the first GPU runs (three conflicting data roots, a broken checkpoint chain, non-strict loading, INT8 calibration without preprocessing, student benchmarks that had silently run on random weights, and a possible silent CPU fallback); all are fixed with regression tests. A default-path smoke run on the real data (tiny models, 1 epoch, CPU) exercised teacher, KD, export and benchmark end to end; real-image parity of ONNX Runtime vs eager passed (max abs logit diff 1.9e-6, 100% top-1).

| Synthetic pipeline check (582 images, 64 px, CPU; not SEM evidence) | Precision | Macro-F1 (6), test | Macro-F1 (4), test | Images/sec, bs 32 | p99 (ms) | Peak mem |
| --- | --- | --- | --- | --- | --- | --- |
| resnet18 stand-in teacher, 4 epochs | FP32 eager | 0.635 | 0.952 | 303 | 140 | n/a (CPU) |
| EfficientNet-B0 student, KD 4 epochs (eager / compile / ORT) | FP32 | 0.495 | 0.671 | 311 / 443 / 847 | 132 / 92 / 44 | n/a (CPU) |
| same student, CPU PTQ (fbgemm, min/max) | INT8 (CPU) | 0.132 | 0.198 | n/a | n/a | n/a |
| same student, fake-quant QAT, 26 extra steps | INT8 sim. (CPU) | 0.540 | 0.810 | n/a | n/a | n/a |

Source: `results/synthetic_cpu_2026-11-03/` (single runs, about 20% CPU timing variance). Speed columns are CPU only and are not evidence for the GPU targets. ORT and compile rows are admitted on real-image parity (`08_parity_check.log`); the old noise-based harness parity did not pass and was replaced. QAT outscored its FP32 parent because it trained 26 extra steps, so this run does not isolate quantization; the real comparison uses trained QAT vs matched PTQ, with an FP32 control trained for the same steps.

## Remaining bottlenecks

- **GPU access unverified.** No Greene partition, account association, module set or container has been checked; every Slurm partition line is a placeholder. No teacher can be trained until this is verified. DINOv2 weights must be pre-downloaded on a login node.
- **TensorRT and GPU memory unexercised.** Engine builds, ORT CUDA/TensorRT providers and NVML memory have never run; INT8 accuracy so far is CPU only. Fallback: ONNX Runtime CUDA, reported as such.
- **Data caveats.** Class 3 dominates accuracy; val holds only 8 c1 and 34 c6 images. The leak probe has little headroom because class 6 is separable from any image edge, and the bottom strip scores above the control (likely content); a saliency check is planned after training. Duplicate-detector recall is unmeasured.

## Contributions by each teammate

### Al-Zayed Al-Hassan (aa13489)

- Proposal text; repository, conventions, 178 tests, plan and Slurm scripts (AI-assisted, under his direction); synthetic CPU pipeline run; three-reviewer audit and fix pack; real-data download, verification, split and leak probe (`results/real_data_2026-11-03/`, `splits/carinthia_seed42.json`); this draft.

### Sharvin Gavad (sg9469)

- Authored the ranked project-ideas document (Oct 14) whose top pick, SEM defect classification with KD, QAT and TensorRT on Carinthia, became the project. Further assigned work (teacher fine-tune, export) is scheduled in Milestones.

## References

1. Huang et al., Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers, ASMC 2025 (arXiv:2506.03345). 2. Hao et al., One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation, NeurIPS 2023 (arXiv:2310.19444).
