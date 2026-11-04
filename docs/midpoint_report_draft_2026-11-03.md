<!--
DRAFT of the Midpoint Project Checkpoint, generated 2026-11-03 from committed results only.
Due November 13, 2026, 11:59 PM on Brightspace. 2-page PDF. Render: python3 scripts/make_midpoint_pdf.py --input docs/midpoint_report_draft_2026-11-03.md --output results/midpoint_draft_2026-11-03.pdf
NOT submitted. A teammate reviews and uploads. No automated environment submits anything.
Every number below is SYNTHETIC-DATA / CPU unless the Device column says A100 (none do yet).
Team decision before submitting: the code in this repo was produced with an AI coding assistant working under
Zayed's direction; check the course policy on AI assistance and disclose accordingly.
-->

# Fast, lightweight SEM defect classification for inline wafer inspection

**Midpoint Project Checkpoint, ECE-GY 9143 HPML, NYU Tandon, Fall 2026.**
Team: Al-Zayed Al-Hassan (aa13489), Sharvin Gavad (sg9469). Compute: Greene HPC, account ece_gy_9143_b-2026fa, one A100 (no GPU job yet). Repo: github.com/alzaeda19/hpml-sem-defect-classification.

**Goal.** Compress an FP32 DINOv2 ViT-B/14 teacher fine-tuned on the Carinthia SEM defect dataset (4,591 grayscale JPEGs, 6 classes) into a small INT8 student (EfficientNet-B0 or MobileViT-S) via knowledge distillation (KD) and quantization-aware training (QAT), serve it through TensorRT, and explain every gain. Proposed targets, not yet achieved: at least 10x images/sec, at least 4x lower peak GPU memory, at most 1 point macro-F1 lost on the same A100.

## Milestones

| Dates | Milestone | Owner | Status |
| --- | --- | --- | --- |
| Oct 26 to Nov 3 | Repo, dataset verification notes, full pipeline implemented and exercised on CPU with synthetic data | Zayed | Done (synthetic, CPU) |
| Oct 20 to Nov 2 | Carinthia download and verification, splits, teacher fine-tune at 224 px, FP32 profile on A100 | Sharvin | Not started (slipped) |
| Nov 3 to Nov 16 | Distillation sweep (EfficientNet-B0, MobileViT-S), PTQ vs QAT on real data | Zayed | Not started |
| Nov 17 to final | A100 benchmarks (Zayed); ONNX / TensorRT export, NFFA resolution / FlashAttention sweep, roofline (Sharvin); demo, report, presentation (both) | Both | Not started |

## Completed milestones and actual results

**Dataset verification (done; no real-data training yet).** Carinthia's Zenodo record confirms 4,591 images, 134 MB, CC BY 4.0, labels 1..6 with 8 images in class 2 and 4 in class 5. Two findings are handled in the data module: the right-edge black border is 3 px for defect classes and 2 px for no-defect, so it leaks the label and is cropped; classes 2 and 5 are too small to split, so macro-F1 is reported over six and over the four populated classes, with the 1-point target judged on the latter (`docs/PLAN.md`). NFFA-Europe's live record is 25,430 images / 16.7 GB (proposal: 21,169 / 13.6 GB); a two-category subset will be used.

**Pipeline implemented and exercised end to end (done; synthetic data, CPU).** The repository holds the data loader with rare-class-aware splits, teacher fine-tune, KD with a temperature/alpha sweep, PTQ and QAT with Q/DQ ONNX export, a benchmark harness (eager, torch.compile, ONNX Runtime, TensorRT runner), a roofline counter, six unsubmitted Slurm scripts and 103 passing CPU tests. On Nov 3 the whole chain ran on a 582-image synthetic stand-in with Carinthia's imbalance pattern (64 px; resnet18 as stand-in teacher, since DINOv2 weights cannot be downloaded there), in an isolated `data_synthetic/` root, reproducible with `scripts/run_synthetic_smoke.sh`. The run exposed and fixed three integration bugs, each now covered by a regression test (teacher and KD transforms expected tensors but got PIL images; the bench loader ignored the KD checkpoint key, so student benches had run on random weights). The table proves the pipeline, not anything about SEM defects.

| Model (synthetic, 64 px; paths under results/synthetic_cpu_2026-11-03/artifacts/) | Precision | Device | Macro-F1 (6) | Macro-F1 (4) | Images/sec, bs 32 | p99 (ms), bs 32 | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| resnet18 stand-in teacher, 4 epochs | FP32 eager | CPU | 0.635 | 0.952 | 303 | 140 | teacher_synth_resnet18_64/, bench_synth_teacher_* |
| EfficientNet-B0 student, KD 4 epochs | FP32 eager | CPU | 0.504 (val) / 0.495 (test) | 0.756 (val) / 0.671 (test) | 311 | 132 | distill_synth_effb0_64/, quant_*, bench_*_eager_cpu/ |
| same student, torch.compile / ONNX Runtime | FP32 | CPU | same weights | same weights | 443 / 847 | 92 / 44 | bench_synth_student_effb0_{compile,ort}_cpu/ |
| student, PTQ (FX, fbgemm, min/max, 128 calib imgs) | INT8 (CPU) | CPU | 0.132 (test) | 0.198 (test) | n/a | n/a | quant_synth_effb0_64/quant_smoke.json |
| student, fake-quant QAT (+26 steps) | INT8 fake-quant (CPU) | CPU | 0.540 (test) | 0.810 (test) | n/a | n/a | quant_synth_effb0_64/quant_smoke.json |
| DINOv2 ViT-B/14 teacher, 224 px (planned) | FP32 | A100 | TBD | TBD | TBD | TBD | results/teacher_fp32_224/ |

Observations: (1) six-class macro-F1 is dominated by the two rare classes (F1 = 0 for every model) at 0.95 accuracy, hence the four-class headline metric; (2) EfficientNet-B0 has 4.6x fewer FLOPs than resnet18 at 64 px (0.064 vs 0.296 GFLOPs/image) yet the same eager CPU throughput (311 vs 303 img/s; depthwise convolutions, 2.0 vs 5.8 FLOP/byte), so the gain needs a fused backend: ONNX Runtime gives 2.7x and torch.compile 1.4x over eager (CPU timings vary about 20% between runs); (3) min/max PTQ on an undertrained student collapses (0.20 accuracy) while fake-quant QAT recovers (with 26 extra steps); (4) DINOv2 ViT-B/14 at 224 px is 46.3 GFLOPs, 724x the student. Q/DQ export: 164 Q + 164 DQ nodes, verified by ONNX Runtime.

## Remaining bottlenecks

- **No real data and no GPU run yet.** `data.zip` (134 MB) is not on Greene scratch, so native image size and the counts of classes 1, 3, 4, 6 are unknown (`scripts/verify_dataset.py` fills them); the Oct 20 to Nov 2 milestone slipped (HW3, Oct 28).
- **Slurm partition and weights.** Sbatch partitions are placeholders; the Oct 12 course email names an OOD setting `c12m85-a100-1`, which direct `sbatch` may not accept (verify with `sinfo`, `sacctmgr`). DINOv2 weights must be pre-downloaded on a login node.
- **TensorRT INT8 unexercised; parity protocol.** The TensorRT path has never executed (fallback: ONNX Runtime CUDA EP, reported as such); CPU INT8 numbers are accuracy evidence only. The harness's parity check feeds N(0,1) noise, on which this BatchNorm network emits logits near 16,000 and ONNX Runtime / torch.compile differ from eager by 6.5% / 8.7% relative at 96.9% top-1 agreement, so that check is uninformative; on 32 real test images both match eager to 3e-4 absolute (1.7e-6 relative) at 100% top-1 (`08_parity_check.log`). The harness must use real images (`scripts/parity_check.py` does).

## Contributions by each teammate

### Al-Zayed Al-Hassan (aa13489)

- Proposal text; dataset and citation verification (`docs/DATASET_NOTES.md`); repository, conventions, package, 103 tests, plan, briefs, Slurm scripts (commits cbc76bf onward; GitHub repo, invitation to Sharvin); Nov 3 synthetic CPU end-to-end run, three integration fixes, quantization and parity drivers, reproduction script (`results/synthetic_cpu_2026-11-03/`, `scripts/`); this draft.

### Sharvin Gavad (sg9469)

- Authored `HPML_Project_Ideas_Ranked.pdf` (byline @Sharvin, dated Oct 14, 2026; provided to Zayed that day), which ranked eight ideas and proposed the SEM defect classifier with distillation, QAT and TensorRT on Carinthia as its top pick; that pick became the project. No other contribution is evidenced in the repository or in materials seen by this draft's author; no commits yet. Owns the data download, verification and teacher fine-tune milestone (`results/verify_dataset/`, `results/teacher_fp32_224/`).

## References

1. Huang et al., Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers, ASMC 2025 (arXiv:2506.03345). 2. Hao et al., One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation, NeurIPS 2023 (arXiv:2310.19444).
