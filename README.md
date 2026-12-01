# Fast, Lightweight SEM Defect Classification for Inline Wafer Inspection

Al-Zayed Al-Hassan and Sharvin Gavad · ECE-GY 9143, NYU Tandon · Fall 2026

We compared a DINOv2 teacher with EfficientNet students trained with cross-entropy (CE) and knowledge distillation (KD). We measured matched model-forward inference on an NVIDIA A100-SXM4-40GB and tested FP32 compilation, BF16, and quantization. Our best-supported batch-1 candidate was the compiled FP32 CE student, not an INT8 engine.

## Results

| Experiment | Result | Evidence |
|---|---|---|
| Frozen held-out test (688 images) | Compiled CE FP32: 99.709% accuracy, 0.993770 four-class macro-F1, 0.995847 six-class macro-F1. Primary four-class macro-F1 was 0.294 percentage points below the teacher, within the frozen 1-point limit. | Job 43337, approved manifest, opening receipt and aggregate summary |
| Compiled vs. eager CE, batch 1 | Median of three run medians: 9.0954 → 3.8421 ms p50 (2.37×); 9.9357 → 4.1626 ms p99 (2.39×). Warm synchronized GPU model forward; excludes compile and I/O. Held-out compiled/eager top-1 matched 688/688, maximum logit difference 0.0001221 (tolerance 0.001). | Jobs 43186, 43201, 43209, 43337 |
| Matched eager FP32, batch 64 | Teacher 363.4 img/s; CE 4,137.7 img/s (11.39×); KD 4,152.8 img/s. CE's tracked allocator memory was higher than the teacher's in this benchmark. | Job 43136 |
| Symmetric activation PTQ | On the 688-image validation set, six-class macro-F1 fell from 0.982453 (FP32) to 0.019608 (symmetric weight/activation PTQ). The weights-only diagnostic retained 0.982453. | Jobs 43252, 43287 |
| Trained W8A8 fake-quant QAT | Four-class validation macro-F1 0.973472 versus 0.973679 for its FP32 training control; six-class macro-F1 0.815648 versus 0.982453. Export comparison: 686/688 matching labels and max logit difference 8.130293 versus 0.001 tolerance, so the CPU ONNX export did not pass. | Job 43321 |
| TensorRT 10.3, same QAT weights on one A100 | Q/DQ increased batch-one GPU p50 by 12.44% (1.04639 → 1.17651 ms). At batch 64, throughput rose 1.61% (6,536 → 6,641 images/s). Builder-reported activation memory fell about 59% at both sizes. | [Job 51645 timings, layer profiles and evidence](docs/closeout/TENSORRT_51645.md) |

The holdout evaluated only the predeclared configurations. One validation and one test example support class c5 in their respective splits, so rare-class estimates should not be generalized. No INT8 held-out accuracy, deployed INT8 engine, or verified FlashAttention speedup is claimed.

## Reproduction

Use revision `7b8a6aa406ed56c7f135c949b35459073794f64e` for the measured implementation, with the authorized Carinthia dataset, pinned seed-42 split, and job 41659 checkpoints. The closeout evidence bundles contain job logs, model/manifest receipts, and raw metric records. The [closeout evidence and Burst launchers](docs/closeout/) are archived with the [presentation](docs/closeout/SEM_Project_Presentation.pdf). Keep the opened held-out partition out of tuning; use validation for follow-on checks.

Job 51645 compared fixed-shape FP32 and Q/DQ engines built from the same job 43321 QAT checkpoint. The timed layer profiles confirm INT8 execution in all 81 convolutions and the classifier matrix multiply at each batch size. Pooling used FP32. Storing all 82 weight scales as constants preserved CPU ONNX logits on all 688 validation images. GPU prediction parity on real images remains unverified. The throughput difference is from one paired run.

## Layout

```
configs/            YAML configs per experiment
src/semdefect/
  common/           metrics, seeding, synthetic data (shared, frozen)
  data/             Carinthia loader, leakage-safe splits, verification   (workstream 1)
  teacher/          DINOv2 teacher fine-tune + profiling                   (workstream 2)
  distill/          student factories, KD losses, distillation loop        (workstream 3)
  quant/            PTQ, QAT, ONNX / TensorRT export                       (workstream 4)
  bench/            benchmark harness, roofline, hardware analysis         (workstream 5)
scripts/slurm/      sbatch scripts for Greene (account ece_gy_9143_b-2026fa); never auto-submitted
scripts/            local helper scripts (dataset verification etc.)
tests/              CPU-only pytest suite on synthetic data
docs/               conventions, dataset notes, plan, briefs, midpoint report template
results/            metrics.json / bench.csv per run (git-ignored except summaries)
```

## Setup

```
pip install -e ".[export,dev]"
pytest
```

Read `docs/CONVENTIONS.md` before editing, `docs/DATASET_NOTES.md` before touching data, and `docs/PLAN.md`
for milestones and the Nov 13 midpoint checkpoint.
