<!--
Midpoint Project Checkpoint template. ECE-GY 9143 HPML, Fall 2026.
Due November 13, 2026, 11:59 PM on Brightspace (timezone unlabeled on the site; treat as New York time).
2-page PDF. Render with `make midpoint-pdf` (scripts/make_midpoint_pdf.py), which refuses more than 2 pages.
A teammate uploads the reviewed PDF. No automated environment submits anything.

Honesty rules (read before filling):
1. Only numbers that come from committed files under results/<run>/metrics.json or results/<run>/bench.csv.
   Cite the path next to the number. If no file exists, the cell stays "TBD, run pending".
2. Quantization measured on CPU is labelled "CPU" in the table and in the text. Do not describe CPU INT8
   results as GPU results.
3. No proposal target is described as achieved unless a committed bench.csv and metrics.json pair shows it
   on the A100. Until then, targets are "proposed".
4. The final presentation must corroborate everything written here. If it is not reproducible from the repo,
   it does not go in.
5. No em dashes anywhere.
-->

# Fast, lightweight SEM defect classification for inline wafer inspection

<!-- Section 1 of 5 required: Project title and team. Keep this block to three lines. -->
**Midpoint Project Checkpoint, ECE-GY 9143 High Performance Machine Learning, NYU Tandon, Fall 2026.**
Team: Al-Zayed Al-Hassan (aa13489), Sharvin Gavad (sg9469). Compute: Greene HPC (cloud bursting), Slurm account ece_gy_9143_b-2026fa, one A100.

**Goal.** Compress an FP32 DINOv2 ViT-B/14 teacher fine-tuned on the Carinthia SEM defect dataset (4,591 grayscale JPEGs, 6 classes) into a small INT8 student (EfficientNet-B0 or MobileViT-S) via knowledge distillation and quantization-aware training, serve it through TensorRT, and measure and explain every speed and memory gain. Proposed targets, not yet achieved: at least 10x images/sec, at least 4x lower peak GPU memory, no more than 1 point macro-F1 lost on the same A100; the p99 latency target is set after the first FP32 profile.

## Milestones

<!-- Section 2 of 5 required: Milestones. Copy the status column from docs/PLAN.md on the day you render. -->

| Dates | Milestone | Owner | Status |
| --- | --- | --- | --- |
| Oct 26 | Repo scaffold, conventions, dataset verification notes | Zayed | Done |
| Oct 20 to Nov 2 | Data pipeline (download, verify, leakage-safe splits), teacher fine-tune at 224 px, FP32 profile | Sharvin | TBD |
| Nov 3 to Nov 16 | Distillation sweep (EfficientNet-B0, MobileViT-S), PTQ vs QAT | Zayed | TBD |
| Nov 17 to Nov 30 | Benchmark harness (Zayed), ONNX / TensorRT export (Sharvin) | Both | Not started |
| Dec 1 to Dec 7 | Resolution / FlashAttention sweep on an NFFA-Europe subset, roofline | Sharvin | Not started |
| Dec 8 to final | Demo, final report, presentation | Both | Not started |

## Completed milestones and actual results

<!-- Section 3 of 5 required. One short paragraph per completed milestone, then the table.
     Every number in the table must be copied from a committed file. Put the path in the Source column.
     Rows with no committed file keep "TBD, run pending" in every numeric cell.
     Macro-F1 (6) is over all six classes; Macro-F1 (4) is over classes 1, 3, 4, 6 (see DATASET_NOTES.md).
     Throughput, peak memory and latency rows come from bench.csv (columns per docs/BENCH_PROTOCOL.md).
     Device column: "A100" only for runs executed on Greene; "CPU" for anything run locally. -->

**Dataset verification (done, no training yet).** The Zenodo record for Carinthia was checked against the proposal: 4,591 images, 134 MB, CC BY 4.0, labels 1..6 with class 2 holding 8 images and class 5 holding 4. Two issues were found and are handled in the data module: the right-edge black border is 3 px for defect classes and 2 px for the no-defect class, so it leaks the label and is cropped off every image; and classes 2 and 5 are too small to split, so we report macro-F1 over six classes and over the four well-populated classes, and judge the 1-point target on the four-class number. The NFFA-Europe record now lists 25,430 images / 16.7 GB (the proposal said 21,169 / 13.6 GB); we will use a two-category subset.

<!-- Paste a sentence per additional completed milestone here, e.g.
     "Teacher fine-tune (done). DINOv2 ViT-B/14 at 224 px, seed 42, split data/splits_seed42.json,
      results/teacher_fp32_224/metrics.json: macro-F1 (6) = X, macro-F1 (4) = Y, per-class F1 ..." -->

| Model | Precision | Device | Macro-F1 (6) | Macro-F1 (4) | Images/sec | Peak mem (GB) | p99 (ms) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DINOv2 ViT-B/14 teacher, 224 px | FP32 | A100 | TBD, run pending | TBD, run pending | TBD, run pending | TBD, run pending | TBD, run pending | results/teacher_fp32_224/ |
| EfficientNet-B0 student (KD) | FP32 | A100 | TBD, run pending | TBD, run pending | TBD, run pending | TBD, run pending | TBD, run pending | results/distill_effnetb0_*/ |
| EfficientNet-B0 student, PTQ | INT8 | CPU | TBD, run pending | TBD, run pending | n/a (CPU) | n/a (CPU) | n/a (CPU) | results/quant_ptq_cpu/ |
| EfficientNet-B0 student, QAT | INT8 | CPU | TBD, run pending | TBD, run pending | n/a (CPU) | n/a (CPU) | n/a (CPU) | results/quant_qat_cpu/ |

<!-- Add a MobileViT-S row only if results/distill_mobilevits_*/metrics.json exists. -->

## Remaining bottlenecks

<!-- Section 4 of 5 required. Be specific: what is blocked, why, and the fallback from docs/PLAN.md.
     Delete any bullet that no longer applies on render day. -->

- **Native image resolution is unverified.** The Zenodo record does not state pixel dimensions. If images are about 128 px, the 224 px FP32 ViT baseline is already fast and the 10x throughput gain must come from the student's size rather than token count; the target will be restated after the first profile.
- **Rare classes.** With 8 and 4 images, classes 2 and 5 make six-class macro-F1 noisy. Mitigation: four-class companion metric (decided), leave-k-out split policy recorded in the split JSON.
- **Weight downloads on compute nodes.** DINOv2 weights must be pre-downloaded on the login node into the timm / torch hub cache if compute nodes have no outbound network.
- **TensorRT INT8 on Greene.** If TensorRT or INT8 calibration is unavailable, the fallback is ONNX Runtime with the CUDA execution provider, reported as such.
- **GPU hours and queue time.** One A100, 20 to 40 A100-hours budgeted; PTQ and QAT are validated on CPU before any GPU submission. HW3 (due Oct 28) removed working days from the first milestone window.
- <!-- Add: any run that failed or is still queued on render day, with the job id and the error. -->

## Contributions by each teammate

<!-- Section 5 of 5 required. One subsection per person. Copy from the contribution ledger in docs/PLAN.md.
     Every bullet names a path a grader could open. Do not list planned work here; that belongs in Milestones. -->

### Al-Zayed Al-Hassan (aa13489)

- Repo scaffold, package layout, shared `common/` package (metrics, seeding, synthetic Carinthia generator) and its tests: `src/semdefect/common/`, `tests/test_common_*.py`.
- Conventions and ownership map, dataset verification notes with the border-leak and rare-class findings: `docs/CONVENTIONS.md`, `docs/DATASET_NOTES.md`.
- Project plan, midpoint template and renderer, Makefile, integration contract tests: `docs/PLAN.md`, `scripts/make_midpoint_pdf.py`, `tests/test_integration_contracts.py`.
- <!-- Add on render day: distillation runs (results/distill_*/), PTQ vs QAT runs (results/quant_*/). -->

### Sharvin Gavad (sg9469)

- <!-- Add on render day: Carinthia download and verification (results/verify_dataset/report.json),
     data module and committed splits (src/semdefect/data/, data/splits_seed42.json),
     teacher fine-tune (results/teacher_fp32_224/metrics.json), FP32 profile (results/teacher_fp32_224/bench.csv). -->
- TBD, run pending.

## References

1. Huang et al., "Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers," ASMC 2025, arXiv:2506.03345, DOI 10.1109/ASMC64512.2025.11010396.
2. Hao et al., "One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation," NeurIPS 2023, arXiv:2310.19444.
