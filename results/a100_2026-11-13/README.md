# First A100 run, 2026-11-13

First GPU results of the project: the DINOv2 ViT-B/14 teacher on Carinthia, its inference profile and its FP32
benchmark. Produced by `scripts/hpc/run_pipeline.sh setup` (CPU session) and `run_pipeline.sh gpu` (A100 session)
following `scripts/hpc/RUNBOOK.md`, then packed with `scripts/hpc/pack_results.sh`. Only small text files are here;
checkpoints stay on the cluster (`/scratch/sg9469/hpml-sem-defect-classification/results/*/best.pt`).

| | |
| --- | --- |
| Code | commit `529fb59` as recorded in the logs and provenance files; after a history rewrite that changed only commit messages, the identical code is commit `cc08f84` on branch `sharvin/hpc-pipeline`. `git_dirty: true` in provenance comes from untracked files in the clone (preflight reports no uncommitted tracked changes) |
| Hardware | NVIDIA A100-SXM4-40GB, node `b-19-11`, partition `c12m85-a100-1`, Slurm job 30900, driver 610.43.02 |
| Software | Python 3.11.18 (uv), torch 2.15.0+cu132, timm 1.0.31, onnxruntime 1.31.1, no TensorRT |
| Data | Carinthia, md5 and 4,591 rows verified; CSV sha256 matches `splits/carinthia_seed42.json`; validation split (688 images) only, test split never read (`test_evaluated: false`) |
| Setup session | CPU node `b-10-61`: data 152 s, weights 29 s, preflight 23 s, full test suite passed 115 s |

## Layout

```
README.md            this file
hpc_summary.md/json  summary written by scripts/hpc/summarize.py on the cluster (does not list the unweighted run)
logs/                one log per pipeline stage, stages.tsv (status + seconds), CHANGES.md (deviations from config)
artifacts/<run>/     config.yaml, metrics.json, history.json, provenance.json, bench / profile files per run
```

## Results and how to use them

### 1. Default teacher config collapsed (do not quote its F1 as a result)

`artifacts/teacher_dinov2_224` (`configs/teacher_dinov2.yaml`, `train.class_balanced: true`): validation accuracy
0.010 to 0.029 in all 15 epochs, train loss flat near 10.5. The reported best macro-F1(4) 0.330 (epoch 5) comes
with 2.9 % accuracy, below the 87.4 % of always predicting c3, so the selection metric was fooled by a few lucky
rare-class hits. The c5 F1 of 0.003 is what predicting c5 for nearly every image gives.

Cause: inverse-frequency class weights from the train counts (c3 2,806, c4 203, c6 159, c1 39, c2 6, c5 2),
normalised to mean 1, give c3 about 0.003 and c5 about 4.3, so one c5 image weighs about 1,400 times one c3 image.
The CPU test suite uses synthetic data with milder imbalance and did not catch it.

### 2. Teacher without class weights (diagnostic, the current teacher number)

`artifacts/teacher_dinov2_224_unweighted`: only change `--set train.class_balanced=false` (logged in
`logs/CHANGES.md`, log `logs/10_teacher_unweighted.log`).

| metric (validation, 688 images) | value |
| --- | --- |
| macro-F1, 4 classes (c1, c3, c4, c6), headline | **0.974** |
| macro-F1, 6 classes | 0.816 |
| accuracy | 0.994 |
| per-class F1 | c1 0.93 (8 imgs), c2 1.00 (1), c3 0.998 (601), c4 0.965 (43), c5 0.00 (1), c6 1.00 (34) |
| best epoch / time | 14 of 15, 130 s total (about 7.4 s per epoch) |

Caveats: c2 and c5 have one validation image each, so their F1 is 0 or 1 and macro-F1(6) swings between 0.61 and
0.82 across epochs; c5 (2 training images) is never learned. Train loss 0.42 is the floor for label smoothing 0.1
over 6 classes, so the model fits the training set exactly. c6 F1 of 1.00 still needs the border-leak / saliency
check listed in `STATUS.md`. This is a diagnostic, not the final imbalance choice (team decision pending).

### 3. Speed (valid regardless of the collapse)

Latency and memory depend on the architecture and input size, not on the weight values, so these numbers stand.
Both used the `teacher_dinov2_224/best.pt` weights (sha256 `1f04dd87...`).

Inference profile, batch 32, 224 px (`artifacts/teacher_profile_dinov2_vitb14_224_{fp32,bf16}`, 10 warm-up + 50
timed, `torch.cuda.max_memory_allocated`):

| dtype | p50 ms / batch | images/s | peak memory |
| --- | --- | --- | --- |
| FP32 (matmul TF32 off) | 90.09 | 355 | 635 MB |
| bf16 autocast | 13.55 | 2,360 | 713 MB |

bf16 is 6.6 times faster than strict FP32. The profile kept cuDNN TF32 on (it only touches the patch-embedding
convolution); the benchmark below had it off and gives the same batch-32 latency.

FP32 eager benchmark (`artifacts/bench_teacher_dinov2_224`, harness per `docs/BENCH_PROTOCOL.md`: 20 warm-up +
100 timed, TF32 off, NVML process memory minus a 418 MB context baseline):

| batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| p50 ms | 5.91 | 8.06 | 13.96 | 25.65 | 46.53 | 90.10 | 174.16 |
| images/s | 169 | 248 | 287 | 312 | 344 | 355 | 367 |
| peak MB | 474 | 470 | 518 | 556 | 664 | 856 | 1,246 |

The two memory columns use different scopes (allocator vs NVML process), so compare within a table, not across.

## Open before part 2 (distillation, quantization)

1. Choose the imbalance handling (no weights, softened weights such as 1/sqrt(count) or a capped ratio, or a
   balanced sampler), then rerun the official `teacher` stage: distillation reads `results/teacher_dinov2_224/best.pt`,
   which on the cluster is still the collapsed model.
2. Add a regression test with Carinthia-like imbalance so a collapse like this fails in CI.
