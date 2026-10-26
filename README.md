# Fast, lightweight SEM defect classification for inline wafer inspection

ECE-GY 9143 High Performance Machine Learning, NYU Tandon, Fall 2026.
Team: Al-Zayed Al-Hassan (aa13489), Sharvin Gavad (sg9469).

Compress an FP32 DINOv2 ViT-B/14 teacher fine-tuned on the Carinthia SEM defect dataset into a small INT8
student (EfficientNet-B0 or MobileViT-S) via knowledge distillation and quantization-aware training, serve it
through TensorRT, and measure and explain every speed and memory gain. Targets (proposed, not achieved):
at least 10x images/sec, at least 4x lower peak GPU memory, no more than 1 point macro-F1 lost on the same A100.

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
