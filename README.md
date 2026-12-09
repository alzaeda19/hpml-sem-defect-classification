# Fast, Lightweight SEM Defect Classification for Inline Wafer Inspection

Al-Zayed Al-Hassan and Sharvin Gavad · ECE-GY 9143, NYU Tandon · Fall 2026

We compared a DINOv2 teacher with EfficientNet students trained with cross-entropy (CE) and knowledge distillation (KD). We measured matched model-forward inference on an NVIDIA A100-SXM4-40GB (NYU Burst, archived jobs) and tested FP32 compilation, BF16, quantization, and the teacher’s attention backend. On those runs our best-supported batch-1 candidate was the compiled FP32 CE student, not an INT8 engine. The remaining proposal items (process-level memory, ONNX Runtime CUDA, Nsight kernel mix, GPU vs CPU, high-resolution training, native-resolution teacher, KD sweep) were measured on a rented A100-SXM4-80GB (Runpod, 2026-12-09) with freshly retrained weights; see [Runpod A100-80GB follow-up](#runpod-a100-80gb-follow-up-2026-12-09).

## Results

| Experiment | Result | Evidence |
|---|---|---|
| Frozen held-out test (688 images) | Compiled CE FP32: 99.709% accuracy, 0.993770 four-class macro-F1, 0.995847 six-class macro-F1. Primary four-class macro-F1 was 0.294 percentage points below the teacher, within the frozen 1-point limit. | Job 43337, approved manifest, opening receipt and aggregate summary |
| Compiled vs. eager CE, batch 1 | Median of three run medians: 9.0954 → 3.8421 ms p50 (2.37×); 9.9357 → 4.1626 ms p99 (2.39×). Warm synchronized GPU model forward; excludes compile and I/O. Held-out compiled/eager top-1 matched 688/688, maximum logit difference 0.0001221 (tolerance 0.001). | Jobs 43186, 43201, 43209, 43337 |
| Matched eager FP32, batch 64 | Teacher 363.4 img/s; CE 4,137.7 img/s (11.39×); KD 4,152.8 img/s. CE's tracked allocator memory was higher than the teacher's in this benchmark. | Job 43136 |
| Symmetric activation PTQ | On the 688-image validation set, six-class macro-F1 fell from 0.982453 (FP32) to 0.019608 (symmetric weight/activation PTQ). The weights-only diagnostic retained 0.982453. | Jobs 43252, 43287 |
| Trained W8A8 fake-quant QAT | Four-class validation macro-F1 0.973472 versus 0.973679 for its FP32 training control; six-class macro-F1 0.815648 versus 0.982453. Export comparison: 686/688 matching labels and max logit difference 8.130293 versus 0.001 tolerance, so the CPU ONNX export did not pass. | Job 43321 |
| TensorRT 10.3, same QAT weights on one A100 | Q/DQ increased batch-one GPU p50 by 12.44% (1.04639 → 1.17651 ms). At batch 64, throughput rose 1.61% (6,536 → 6,641 images/s). Builder-reported activation memory fell about 59% at both sizes. | [Job 51645 timings, layer profiles and evidence](docs/closeout/TENSORRT_51645.md) |
| TensorRT predictions on real validation images | At batches 1 and 64, FP32 matched both same-weight references on 688/688 and passed the 0.001 absolute logit tolerance. Q/DQ matched trained PyTorch QAT on 687/688, with maximum logit difference 17.2076. | [GPU validation, job 53287](docs/closeout/VALIDATION_53287.md) |
| Teacher FlashAttention at batch 1 | Full-teacher BF16 latency fell from 14.141 ms with forced math attention to 9.596 ms with forced flash (1.47×). Default BF16 used flash in all 12 blocks. Both forced modes predicted the same classes on 688/688 validation images. | [Kernel traces and timings, job 53287](docs/closeout/VALIDATION_53287.md) |
| ≥4× lower memory, NVML process scope (Runpod) | Met at batch 1: CE FP32 eager 66 MB vs teacher 398 MB (6.03×); TensorRT 10.3 FP32 50 MB (7.96×). Not met at batch 64: PyTorch eager CE 966 vs 1,214 MB (1.26×); best student configuration BF16 eager 564 MB (2.15×); best FP32 backend TensorRT 10.3 688 MB (1.76×). | [Memory table](docs/closeout/gapfill/memory_table.md) |
| Backends at batch 64 (Runpod) | Teacher 372.2 img/s. CE eager 4,417.9 (11.87×), torch.compile 4,903.2 (13.18×), ONNX Runtime CUDA 4,452.6 (11.96×), TensorRT 10.3 FP32 6,856.9 (18.42×). TensorRT FP32 matched eager top-1 on 64/64 real validation images. | [Backends table](docs/closeout/gapfill/backends_table.md) |
| KD T × α sweep, 9/9 cells (Runpod, validation) | Best T=8, α=0.5: four-class macro-F1 0.9766, tied with T=2, α=0.9 and broken by validation loss. The other seven cells scored 0.9739; the CE student scored 0.9741. All nine cells and CE had the same accuracy (0.9942), so KD ≈ CE on validation. | [KD sweep](#kd-temperature--α-sweep) |
| High-resolution training, FlashAttention (Runpod) | At 1022 px (5,330 tokens), BF16 FlashAttention cut the training step from 1,174.9 ms (FP32 standard attention, batch 2) to 105.6 ms and peak memory from 46,486 MB to 5,178 MB. The largest batch rose from 2 to 32 (128 with gradient checkpointing). | [High-resolution table](#high-resolution-training-224--518--1022-px) |
| Native 476 px teacher (Runpod, validation) | Four-class macro-F1 0.9546 at 476 px vs 0.9591 at 224 px; accuracy 0.9927 at both. Native resolution did not help. | [Native resolution](docs/closeout/gapfill/native_resolution.md) |
| TensorRT INT8 on Runpod | The symmetric W8A8 QAT Q/DQ ONNX kept validation four-class macro-F1 0.9735 (ORT CPU; FP32 ONNX 0.9741), but TensorRT 11.5 and 10.3 both failed to build it. INT8 rows stay on archived job 51645. | [INT8 limitation](#tensorrt-int8-limitation) |
| Laptop CPU demo | 40 validation images, 4 threads: PyTorch teacher p50 255.1 ms, ONNX Runtime student p50 12.9 ms (19.8× faster), 100% agreement, accuracy 0.975 for both. | [Demo record](docs/closeout/gapfill/laptop_demo_headless_40.json) |

The holdout evaluated only the predeclared configurations. One validation and one test example support class c5 in their respective splits, so rare-class estimates should not be generalized. The frozen held-out decision applies to compiled FP32 CE. The INT8 and teacher attention follow-ups used validation only. Runpod rows use retrained weights and validation only; compare them only with the Runpod teacher.

### One results table and charts

Every optimization as one row ([table](docs/closeout/figures/results_table.md), [CSV](docs/closeout/figures/results_table.csv)). The Hardware column gives the source. Archived rows come from the A100-SXM4-40GB evidence bundles; their quality is held-out test four-class macro-F1 from the frozen evaluation (job 43337) unless marked as validation. Runpod rows come from [docs/closeout/gapfill](docs/closeout/gapfill/) (A100-SXM4-80GB, retrained weights, validation only); their "B64 vs teacher" uses the Runpod teacher. Memory scope differs by row: PyTorch allocator, NVML process, or TensorRT-managed (archived TensorRT rows). Compare memory only within one scope. Size MB is the checkpoint `model_size_mb` for PyTorch rows and the serialized engine size (batch 1 / batch 64 engine) for TensorRT rows.

| Configuration | Hardware | Size MB | B1 p50 ms | B1 p99 ms | B64 img/s | B64 vs teacher | B64 peak MiB (scope) | Quality | Jobs |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Teacher FP32 eager | A100-SXM4-40GB (Burst, archived) | 327.09 | 5.572 | 6.013 | 363.4 | 1.00x | 942.3 (torch allocator) | test 0.99671 | 43136 |
| CE FP32 eager | A100-SXM4-40GB (Burst, archived) | 15.58 | 8.657 | 8.816 | 4137.7 | 11.39x | 1273.3 (torch allocator) | test 0.99377 | 43136 |
| KD FP32 eager | A100-SXM4-40GB (Burst, archived) | 15.58 | 8.516 | 8.661 | 4152.8 | 11.43x | 1273.3 (torch allocator) | test 0.99671 | 43136 |
| CE BF16 eager | A100-SXM4-40GB (Burst, archived) | 15.58 | 12.27 | 12.841 | 4994.4 | 13.74x | 446.8 (torch allocator) | test 0.99377 | 43163 |
| CE FP32 compiled | A100-SXM4-40GB (Burst, archived) | 15.58 | 3.842 | 4.163 |  |  |  | test 0.99377 (frozen candidate) | 43186, 43201, 43209 |
| CE TensorRT FP32 | A100-SXM4-40GB (Burst, archived) | 21.56/18.83 | 1.046 | 1.05 | 6536.1 | 17.98x | 627 (TRT-managed) | val 688/688 parity | 51645, 53287 |
| CE TensorRT INT8 (Q/DQ) | A100-SXM4-40GB (Burst, archived) | 6.91/7.70 | 1.177 | 1.18 | 6641.3 | 18.27x | 255 (TRT-managed) | val 682/688 correct; no test score | 51645, 53287 |
| Teacher FP32 eager (Runpod) | A100-SXM4-80GB (Runpod) | 327.09 | 5.135 | 5.743 | 372.2 | 1.00x | 1214.0 (nvml process) | val 0.95910 (retrained) | Runpod 2026-12-09 mem_teacher_fp32_nvml_process |
| CE FP32 eager (Runpod) | A100-SXM4-80GB (Runpod) | 15.58 | 6.245 | 9.044 | 4417.9 | 11.87x | 966.0 (nvml process) | val 0.97409 | Runpod 2026-12-09 mem_ce_fp32_cudnnon_nvml_process |
| CE FP32 torch.compile, batch 1-64 sweep (Runpod) | A100-SXM4-80GB (Runpod) | 15.58 | 9.723 | 10.838 | 4903.2 | 13.18x | 464.7 (torch allocator) | same weights as CE (val 0.97409) | Runpod 2026-12-09 compile_ce_fp32_sweep |
| CE ORT CUDA FP32 (Runpod) | A100-SXM4-80GB (Runpod) | 15.29 | 2.653 | 5.679 | 4452.6 | 11.96x | 900.0 (nvml process) | same ONNX: val 0.97409 (ORT CPU eval) | Runpod 2026-12-09 ort_cuda_ce_fp32 |
| CE TensorRT 10.3 FP32 (Runpod) | A100-SXM4-80GB (Runpod) | 20.89/18.86 | 1.375 | 1.629 | 6856.9 | 18.42x | 688.0 (nvml process) | val parity top-1 1.0 on 64 images | Runpod 2026-12-09 trt10_fp32_b1, trt10_fp32_b64 |
| Teacher FP32 eager, CPU batch 1 (Runpod host) | AMD EPYC 7713 CPU, 16 threads (Runpod host) | 327.09 | 83.514 | 93.917 |  |  |  | val 0.95910 | Runpod 2026-12-09 cpu_teacher_fp32 |
| CE FP32 eager, CPU batch 1 (Runpod host) | AMD EPYC 7713 CPU, 16 threads (Runpod host) | 15.58 | 17.853 | 25.973 |  |  |  | val 0.97409 | Runpod 2026-12-09 cpu_student_fp32 |

The compiled row's batch-1 p50/p99 are the median of three paired jobs; the CE eager row above is job 43136, so its batch-1 latency differs slightly from the paired eager median (9.0954 ms) in the results table at the top.

![Study pipeline](docs/closeout/figures/pipeline.png)
![Throughput vs batch size](docs/closeout/figures/throughput_vs_batch.png)
![Batch-1 latency per backend](docs/closeout/figures/latency_batch1.png)
![Peak allocator memory vs batch size](docs/closeout/figures/memory_vs_batch.png)
![A100 roofline with measured points](docs/closeout/figures/roofline.png)
![p50 and p99 latency vs batch size](docs/closeout/figures/latency_vs_batch.png)

The figures above use the archived A100-40GB runs. The Runpod figures are in the [follow-up section](#runpod-a100-80gb-follow-up-2026-12-09).

### Per-class F1 on the frozen held-out test

Job 43337, 688 test images, from the archived `summary.json`. Supports are 8 / 1 / 601 / 43 / 1 / 34. c2 and c5 have one test image each, so their F1 is 0 or 1 from a single prediction.

| Model | c1 (n=8) | c2 (n=1) | c3 (n=601) | c4 (n=43) | c5 (n=1) | c6_no_defect (n=34) | 4-class | 6-class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher FP32 eager | 1.0000 | 1.0000 | 0.9983 | 0.9885 | 0.0000 | 1.0000 | 0.996710 | 0.831140 |
| CE FP32 eager | 1.0000 | 1.0000 | 0.9983 | 0.9767 | 1.0000 | 1.0000 | 0.993770 | 0.995847 |
| CE FP32 compiled | 1.0000 | 1.0000 | 0.9983 | 0.9767 | 1.0000 | 1.0000 | 0.993770 | 0.995847 |
| KD FP32 eager | 1.0000 | 1.0000 | 0.9983 | 0.9885 | 0.0000 | 1.0000 | 0.996710 | 0.831140 |

The teacher and the KD student both sent the single c5 image to c3 (six-class F1 0.831140); the CE student classified it correctly but sent one c4 image to c3. The four-class primary metric (c1, c3, c4, c6) is what the 1-point target uses. [Table](docs/closeout/figures/per_class_f1.md), figure: 

![Per-class F1, frozen held-out test](docs/closeout/figures/per_class_f1.png)

Regenerate the table and figures from the archived evidence (CPU only): `PYTHONPATH=src python scripts/closeout/make_results_figures.py --extract`.

### Observations

- **Throughput target met; memory target met at batch 1 only.** At batch 64 the CE student reached 11.39× the teacher's eager FP32 throughput (target ≥10×) and stayed within the 1-point macro-F1 limit on the held-out test. In the archived run its PyTorch allocator peak (1,273.3 MiB) was higher than the teacher's (942.3 MiB). The Runpod NVML process re-test met ≥4× at batch 1 (6.03× eager, 7.96× TensorRT 10.3 FP32). No configuration met it at batch 64 (FP32 eager 1.26×, TensorRT 10.3 FP32 1.76×, best BF16 eager 2.15×).
- **The student's FP32 memory is not model memory.** CE FP32 eager already peaks at about 919 MiB at batch 1, while its weights are 15.6 MB. The same model in BF16 peaks at 31 MiB at batch 1 and 447 MiB at batch 64. Our hypothesis was cuDNN autotuning (`cudnn.benchmark=True`) workspace for FP32 convolutions. The Runpod re-test confirmed it: the CE FP32 batch-1 allocator peak was 919 MB with autotune on and 36 MB with it off (p50 6.27 vs 6.54 ms). NVML process memory, sampled after each timed iteration, was 66 MB either way, so the workspace is not held during timed inference.
- **A smaller model is not automatically faster at batch 1.** In eager PyTorch the student (8.66 ms) was slower than the teacher (5.57 ms) at batch 1: EfficientNet-B0 launches many small kernels, so launch overhead dominates. Compilation cut student batch-1 p50 to 3.84 ms (2.37× vs paired eager) and a TensorRT FP32 engine to 1.05 ms of GPU compute. The compile gain did not reproduce on Runpod: compiled batch-1 p50 was 9.72 ms vs 6.54 ms eager (both `cudnn.benchmark` off, allocator scope). We did not isolate the cause; it was a different GPU, driver and PyTorch build (2.8.0+cu128).
- **Roofline.** The teacher at batch 64 reaches about 16.0 TFLOP/s, about 82% of the 19.5 TFLOP/s FP32 peak, at about 73 FLOP/byte: it is compute-bound. The student sits at about 4 FLOP/byte, left of the FP32 ridge (about 13 FLOP/byte): it is memory/launch-bound, and at batch 1 it achieves only about 0.09 TFLOP/s. This is why INT8 tensor cores did not help batch-1 latency. Byte counts are an eager upper-bound estimate; fused engines move fewer bytes. Points: [roofline_points.json](docs/closeout/figures/roofline_points.json).
- **INT8 was not worth it here.** Same-weight TensorRT Q/DQ was 12.44% slower than FP32 at batch 1 and only 1.61% faster at batch 64, and it did not pass strict PyTorch parity. Reformat layers took 27% of Q/DQ batch-1 profile time. On Runpod, TensorRT 11.5 and 10.3 both failed to build the retrained Q/DQ model ([details](#tensorrt-int8-limitation)).
- **Tensor cores ran only with BF16.** In Nsight Systems, the teacher at BF16 batch 64 spent 51.8% of kernel time in FP16/BF16 tensor-core kernels and the CE student at BF16 batch 64 spent 18.2%. FP32 profiles (TF32 off) used none.
- **BF16 helps throughput, not batch-1 latency.** CE BF16 raised batch-64 throughput to 4,994 img/s but was slower at batch 1 (12.27 ms) than FP32 eager.

## Runpod A100-80GB follow-up (2026-12-09)

**Hardware note.** The archived jobs ran on NYU Burst A100-SXM4-40GB nodes with the job 41659 checkpoints. Those checkpoints exist only on Burst, so the follow-up retrained the teacher and CE student on a rented Runpod A100-SXM4-80GB (driver 595.112.13, PyTorch 2.8.0+cu128, CUDA 12.8). Rows in this section are compared only with each other, never with the archived rows. Retrained teacher: validation four-class macro-F1 0.9591. Retrained CE student: 0.9741. No test split was read. All tables, parity records, Nsight kernel summaries and the KD grid are in [docs/closeout/gapfill/](docs/closeout/gapfill/). Regenerate them with `PYTHONPATH=src python scripts/closeout/summarize_gapfill.py <run dir> docs/closeout/gapfill`.

### Memory verdict (≥4× lower peak GPU memory)

NVML process scope: per-process GPU memory minus a baseline taken after CUDA context creation. It covers PyTorch, ONNX Runtime and TensorRT allocations alike ([protocol](docs/BENCH_PROTOCOL.md)).

| Configuration | Batch 1 MB | vs teacher | Batch 64 MB | vs teacher |
|---|---:|---:|---:|---:|
| Teacher FP32 eager | 398 | 1.00× | 1,214 | 1.00× |
| CE FP32 eager, `cudnn.benchmark` on | 66 | 6.03× | 966 | 1.26× |
| CE FP32 eager, `cudnn.benchmark` off | 66 | 6.03× | 986 | 1.23× |
| CE BF16 eager, `cudnn.benchmark` on | 62 | 6.42× | 564 | 2.15× |
| CE ONNX Runtime CUDA FP32 | 52 | 7.65× | 900 | 1.35× |
| CE TensorRT 10.3 FP32 | 50 | 7.96× | 688 | 1.76× |
| CE TensorRT 11.5 FP32 | 98 | 4.06× | 704 | 1.72× |

**Verdict:** the ≥4× target is met at batch 1 by every student backend measured at this scope. It is not met at batch 64. FP32 eager reaches 1.26×, the best FP32 backend (TensorRT 10.3) reaches 1.76× (688 vs 1,214 MB), and the best configuration overall, BF16 eager, reaches 2.15× (564 vs 1,214 MB). At batch 64 the student's activations, not its 15.6 MB of weights, set the footprint.

### Backends, GPU vs CPU

Batch-1 latency and batch-64 throughput for the retrained CE student and teacher ([all rows](docs/closeout/gapfill/backends_table.md)). GPU rows: A100-SXM4-80GB. Server CPU rows: the Runpod host's AMD EPYC 7713. Laptop rows: the [demo](#laptop-cpu-demo) on 40 validation images, timed per image.

| Configuration | Device | B1 p50 ms | B1 p99 ms | B64 img/s |
|---|---|---:|---:|---:|
| Teacher FP32 eager | A100-80GB | 5.135 | 5.743 | 372.2 |
| CE FP32 eager | A100-80GB | 6.245 | 9.044 | 4,417.9 |
| CE FP32 torch.compile (batch 1–64 sweep) | A100-80GB | 9.724 | 10.838 | 4,903.2 |
| CE ONNX Runtime CUDA FP32 | A100-80GB | 2.653 | 5.679 | 4,452.6 |
| CE TensorRT 10.3 FP32 | A100-80GB | 1.375 | 1.629 | 6,856.9 |
| CE TensorRT 11.5 FP32 | A100-80GB | 1.393 | 1.583 | 6,999.5 |
| Teacher FP32 eager | EPYC 7713, 16 threads | 83.514 | 93.917 | – |
| CE FP32 eager | EPYC 7713, 16 threads | 17.853 | 25.973 | – |
| CE ONNX Runtime CPU FP32 | EPYC 7713, 4 intra-op threads | 6.471 | 7.045 | 237.3 at batch 32 |
| Teacher FP32, PyTorch | Laptop CPU, 4 threads | 255.14 | 314.44 | – |
| CE FP32, ONNX Runtime | Laptop CPU, 4 threads | 12.90 | 14.88 | – |

The TensorRT FP32 engines matched PyTorch eager top-1 on 64/64 real validation images at batches 1 and 64. The maximum logit difference was 4.96e-05 or less ([parity records](docs/closeout/gapfill/)). The full torch.compile batch sweep (1–64) is in the backends table.

**ONNX Runtime CUDA.** The CUDA execution provider needed `onnxruntime-gpu==1.22.0`. The default onnxruntime 1.32.0 wheel looks for CUDA 13 libraries (`libcublasLt.so.13`) and fell back to CPU on this CUDA 12.8 image; the harness refuses that fallback. The in-process ONNX Runtime CUDA parity run against PyTorch failed with `CUDNN_BACKEND_API_FAILED`, a cuDNN library clash between the two runtimes in one process. The same ONNX model, evaluated on real images with the CPU provider, scored validation four-class macro-F1 0.9741, the same as PyTorch.

### High-resolution training (224 / 518 / 1022 px)

One optimizer step of the DINOv2 ViT-B/14 teacher on random tensors (time and memory only, no accuracy). The profiler confirmed the requested attention kernel in every block. "Max batch" is the largest power of two that fit in 80 GB; step time, throughput and peak memory are at the timed batch.

| px | tokens | config | max batch (pow2) | timed batch | step ms | img/s | peak MB |
|---|---|---|---|---|---|---|---|
| 224 | 257 | FP32, standard attention | 256 | 32 | 308.024 | 103.89 | 7568.7 |
| 224 | 257 | BF16, standard attention | 256 | 32 | 98.174 | 325.95 | 5853.2 |
| 224 | 257 | BF16 + FlashAttention | 256 | 32 | 49.551 | 645.8 | 4236.1 |
| 224 | 257 | BF16 + Flash + grad ckpt | 256 | 32 | 63.46 | 504.25 | 1691.1 |
| 518 | 1370 | FP32, standard attention | 32 | 32 | 2200.892 | 14.54 | 68602.4 |
| 518 | 1370 | BF16, standard attention | 32 | 32 | 1121.096 | 28.54 | 59564.0 |
| 518 | 1370 | BF16 + FlashAttention | 128 | 32 | 248.694 | 128.67 | 17282.1 |
| 518 | 1370 | BF16 + Flash + grad ckpt | 256 | 32 | 313.736 | 102.0 | 4277.9 |
| 1022 | 5330 | FP32, standard attention | 2 | 2 | 1174.909 | 1.7 | 46486.3 |
| 1022 | 5330 | BF16, standard attention | 2 | 2 | 930.798 | 2.15 | 44411.4 |
| 1022 | 5330 | BF16 + FlashAttention | 32 | 2 | 105.551 | 18.95 | 5178.0 |
| 1022 | 5330 | BF16 + Flash + grad ckpt | 128 | 2 | 133.175 | 15.02 | 1888.8 |

At 1022 px, BF16 FlashAttention made training feasible: the step fell from 1,174.9 ms to 105.6 ms at batch 2, and peak memory fell from 46,486 MB to 5,178 MB. At 518 px and batch 32, FP32 standard attention needed 68,602 MB; BF16 FlashAttention needed 17,282 MB. Gradient checkpointing added 26–28% step time and cut peak memory a further 2.5–4.0×.

![High-resolution training step time](docs/closeout/gapfill/hires_step_time.png)
![High-resolution training peak memory](docs/closeout/gapfill/hires_memory.png)
![Largest batch that fits](docs/closeout/gapfill/hires_max_batch.png)

**Native resolution.** The teacher fine-tuned at 476 px (34 × 34 patches, close to the native 480 px) scored validation four-class macro-F1 0.9546, below 0.9591 at 224 px. Six-class macro-F1 was 0.8031 vs 0.8061; accuracy was 0.9927 at both ([table](docs/closeout/gapfill/native_resolution.md)). On this dataset, native resolution did not improve the teacher.

### Nsight Systems kernel mix

Share of GPU kernel time by kernel-name class. This is a name heuristic on cuBLAS, cuDNN and TensorRT kernel names ([raw summaries](docs/closeout/gapfill/nsys/)).

| profile | INT8 tensor core | FP16/BF16 tensor core | TF32 tensor core | FP32 / other (CUDA cores) |
|---|---|---|---|---|
| ce_bf16_b64 | 0.0 | 18.2 | 0.0 | 81.8 |
| ce_fp32_b1_compile | 0.0 | 0.0 | 0.0 | 100.0 |
| ce_fp32_b1_eager | 0.0 | 0.0 | 0.0 | 100.0 |
| ce_fp32_b64 | 0.0 | 0.0 | 0.0 | 100.0 |
| teacher_bf16_b64 | 0.0 | 51.8 | 0.0 | 48.2 |
| teacher_fp32_b64 | 0.0 | 0.0 | 0.0 | 100.0 |
| trt_fp32_b64 | 0.1 | 0.0 | 0.0 | 99.9 |

Tensor cores ran only with BF16: 51.8% of teacher kernel time and 18.2% of CE student kernel time at batch 64. FP32 runs with TF32 off used none. The 0.1% "INT8" in the TensorRT FP32 profile is a heuristic false positive: `cuInt8::nchwToNhwcKernel<float>` is an FP32 layout conversion.

![Kernel mix](docs/closeout/gapfill/kernel_mix.png)

### KD temperature × α sweep

All nine cells completed on the Runpod A100 with the protocol from branch `kd-sweep-handoff`: seed 42, 30 epochs, class weights off, validation-only selection. The training code and config in this repository are identical to the pinned revision `7b8a6aa` (`git diff` is empty for `src/semdefect/distill`, `common`, `data` and `configs/distill_effb0.yaml`). **Deviation:** the teacher was the Runpod retrain (`results/teacher_gapfill_224/best.pt`, SHA-256 `3b466d15…`), not the job 41659 teacher the protocol names. That checkpoint exists only on Burst ([provenance](docs/closeout/gapfill/kd_sweep_provenance.txt), [CSV](docs/closeout/gapfill/kd-validation.csv)).

| T | α | Best epoch | Val macro-F1 (4) | Val macro-F1 (6) | Val accuracy | Val loss |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.5 | 17 | 0.9766 | 0.8177 | 0.9942 | 0.0845 |
| 2 | 0.9 | 4 | 0.9766 | 0.8177 | 0.9942 | 0.1073 |
| 4 | 0.5 | 9 | 0.9739 | 0.8159 | 0.9942 | 0.0760 |
| 2 | 0.5 | 15 | 0.9739 | 0.8159 | 0.9942 | 0.0890 |
| 8 | 0.7 | 26 | 0.9739 | 0.8159 | 0.9942 | 0.0932 |
| 4 | 0.7 | 25 | 0.9739 | 0.8159 | 0.9942 | 0.0934 |
| 2 | 0.7 | 18 | 0.9739 | 0.8159 | 0.9942 | 0.0972 |
| 8 | 0.9 | 15 | 0.9739 | 0.8159 | 0.9942 | 0.1047 |
| 4 | 0.9 | 13 | 0.9739 | 0.8159 | 0.9942 | 0.1049 |
| CE (α=0) | – | 11 | 0.9741 | 0.8161 | 0.9942 | 0.0566 |

The selected cell is T=8, α=0.5 (0.9766). It ties T=2, α=0.9 on four-class macro-F1, and the tie is broken by lower validation loss (0.0845 vs 0.1073). Every cell, and the CE student, had the same validation accuracy (0.9942, 684/688). The F1 differences come from which class the same number of errors fall in. On this validation set, KD did not measurably beat CE.

![KD sweep heatmap](docs/closeout/figures/kd_sweep_heatmap.png)

### TensorRT INT8 limitation

The retrained student's QAT Q/DQ export first used asymmetric activations. TensorRT rejected them: `Non-zero zero point is not supported`. We added an opt-in symmetric-activation mode (`SEMDEFECT_SYMMETRIC_ACT=1`, `src/semdefect/quant/qat.py`); the default stays asymmetric so the archived CPU studies remain reproducible. The symmetric W8A8 Q/DQ ONNX is accurate: validation four-class macro-F1 0.9735 vs 0.9741 for the FP32 ONNX (ORT CPU, 688 images). TensorRT still could not build it:

- TensorRT 11.5: `No supported formats for /conv_head/QuantizeLinear_1`
- TensorRT 10.3: `Could not find any implementation for node PWN(PWN(PWN(/conv_stem/Constant_output_0 + ONNXTRT_Broadcast, ...`

The INT8 rows in the results table therefore remain the archived job 51645 engines (A100-SXM4-40GB, TensorRT 10.3, trtexec), labelled with that hardware.

## Milestones against the proposal

Status of every item in the [proposal](docs/proposal_progress_checked_2026-11-13.pdf) and [midpoint checkpoint](docs/HPML_Midpoint_Proposal.pdf). "Runpod" items were measured on a rented A100-SXM4-80GB with retrained weights (a different GPU from the archived A100-SXM4-40GB runs). Each comparison uses rows from one GPU only.

| Proposal item | Status | Evidence / note |
|---|---|---|
| Carinthia data, leakage-safe seed-42 split, border-leak crop | Done | [Data notes](docs/DATASET_NOTES.md), [split](splits/carinthia_seed42.json) |
| FP32 DINOv2 ViT-B/14 teacher baseline, profiled | Done | Training job 41659, matched benchmark 43136 |
| Distilled student (EfficientNet-B0), CE and KD | Done | Job 41659; frozen test 43337 |
| KD temperature / loss-weight sweep | Done (Runpod, validation only) | 9/9 cells; best T=8, α=0.5, 0.9766 vs CE 0.9741, same accuracy: KD ≈ CE. Teacher was the Runpod retrain, not job 41659 ([KD sweep](#kd-temperature--α-sweep)) |
| INT8 PTQ vs QAT on the student | Done | PTQ collapsed (jobs 43252, 43287); QAT recovered four-class F1 (job 43321) |
| TensorRT INT8 student | Done, diagnostic only | Slower at batch 1, failed strict parity (jobs 51645, 53287). Runpod rebuild failed in TensorRT 11.5 and 10.3 ([INT8 limitation](#tensorrt-int8-limitation)) |
| Target: ≥10× throughput | Met | 11.39× (CE eager FP32, batch 64); 17.98× TensorRT FP32. Runpod: 11.87× eager, 18.42× TensorRT 10.3 FP32 |
| Target: ≤1 point macro-F1 loss | Met | 0.294 points on the frozen held-out test |
| Target: ≥4× lower peak GPU memory | Met at batch 1; not met at batch 64 | Runpod NVML process scope: batch 1 CE eager 66 vs teacher 398 MB (6.03×), TensorRT 10.3 FP32 50 MB (7.96×). Batch 64: eager 966 vs 1,214 MB (1.26×), TensorRT 10.3 FP32 688 MB (1.76×), best BF16 eager 564 MB (2.15×). Archived allocator: CE 1,273.3 vs 942.3 MiB ([verdict](#memory-verdict-4-lower-peak-gpu-memory)) |
| Target: p99 latency (to be fixed after profiling) | Set post hoc | Batch-1 p99 ≤ 5 ms on the A100. The compiled CE student meets it at 4.16 ms. The target was set after the measurements, so it is not an independent test. |
| Deployment: eager, torch.compile, TensorRT, batch 1–64 | Done | Results table above |
| Deployment: ONNX Runtime CUDA, batch 1–64 | Done (Runpod) | Batch 1 p50 2.653 ms; batch 64 4,452.6 img/s; needs `onnxruntime-gpu==1.22.0`. In-process CUDA parity failed (`CUDNN_BACKEND_API_FAILED`); the ORT CPU real-image eval matches PyTorch |
| Hardware analysis: roofline plots | Done | Roofline figure above (from archived measurements) |
| Hardware analysis: Nsight Systems, bf16 vs INT8 tensor-core use | Done (INT8 from job 51645 layer profiles) | Runpod kernel mix: BF16 tensor cores 51.8% (teacher) and 18.2% (CE) of batch-64 kernel time; FP32 none. INT8 execution confirmed in job 51645 layer profiles ([kernel mix](#nsight-systems-kernel-mix)) |
| GPU vs laptop CPU inference | Done | Batch-1 student p50: TensorRT 10.3 FP32 1.375 ms (A100-80GB); ORT CPU 6.471 ms (EPYC 7713); ORT laptop CPU 12.90 ms. Teacher: 5.135 ms GPU, 83.514 ms EPYC, 255.14 ms laptop ([table](#backends-gpu-vs-cpu)) |
| Secondary goal: high-resolution training (224/518/1022 px) with FlashAttention-2, bf16, gradient checkpointing | Done (Runpod; time and memory on random tensors) | 1022 px: step 1,174.9 → 105.6 ms, peak 46,486 → 5,178 MB, max batch 2 → 32 (128 with checkpointing). Native 476 px teacher: val 0.9546 vs 0.9591 at 224 px ([table](#high-resolution-training-224--518--1022-px)) |
| NFFA-Europe dataset for resolutions above 480 px | Not done | The training sweep uses random tensors at 518/1022 px (time and memory only); accuracy beyond native resolution is not measured |
| Demo: teacher vs student side by side | Built, changed from plan | Planned (§7): A100 FP32 teacher vs INT8 TensorRT student. Built: laptop CPU, PyTorch teacher vs ONNX Runtime FP32 student (`scripts/demo/app.py`); see [Laptop CPU demo](#laptop-cpu-demo). 40 validation images: student 19.8× faster, 100% agreement. Recorded MP4 with burned-in captions (`scripts/demo/render_video.py`) |
| Stretch: GPU image decoding with DALI | Not done | Stretch goal; profiling measured model forward only |
| End-to-end inspection readiness | Not evaluated | The study measures model forward, not a deployed inspection system ([methodology](docs/BENCH_PROTOCOL.md)) |

## Limitations

- Rare classes: c2 and c5 have one validation and one test image each, so six-class scores swing on single images.
- One dataset from one production layer; no wafer-level or tool-level split.
- All latency is warm model forward on a GPU-resident input. Image decode, preprocessing, host-to-device transfer and queueing are excluded.
- The INT8 engine is diagnostic: it missed strict parity and has no held-out score. The retrained Q/DQ model did not build in TensorRT 11.5 or 10.3, so INT8 has no Runpod measurement.
- Archived memory rows mix scopes (PyTorch allocator vs TensorRT-managed). The Runpod NVML process re-test uses one scope for all GPU backends, but on a different GPU.
- The p99 target was chosen after the measurements.
- High-resolution accuracy needs a dataset with native images above 480 px (NFFA-Europe); it was not downloaded.
- Runpod results come from a different A100 (80 GB SXM) and freshly retrained checkpoints, not the job 41659 weights. The KD sweep used the retrained teacher, a deviation from the handoff protocol. The torch.compile batch-1 gain from Burst did not reproduce there.
- Experiment tracking: Weights & Biases was not used. Every run's logs, configs, metrics and provenance are in the archived evidence bundles under `docs/closeout/evidence/`.
- FlashAttention-2 ran through PyTorch scaled-dot-product attention with the flash backend (`sdpa_kernel(SDPBackend.FLASH_ATTENTION)`, kernel `aten::_scaled_dot_product_flash_attention`), not the standalone `flash-attn` package. The profiler check confirms the flash kernel ran in every block.
- Class weighting is not uniform across runs; see [Class imbalance](#class-imbalance).
- The demo deviates from the proposal: laptop CPU instead of A100, ONNX Runtime FP32 student instead of INT8 TensorRT (see [Laptop CPU demo](#laptop-cpu-demo)).

## Reproduction

Use revision `7b8a6aa406ed56c7f135c949b35459073794f64e` for the measured implementation, with the authorized Carinthia dataset, pinned seed-42 split, and job 41659 checkpoints. The closeout evidence bundles contain job logs, model/manifest receipts, and raw metric records. The [closeout evidence and Burst launchers](docs/closeout/) are archived with the [presentation](docs/closeout/SEM_Project_Presentation.pdf). Keep the opened held-out partition out of tuning; use validation for follow-on checks.

Job 51645 compared fixed-shape FP32 and Q/DQ engines built from the same job 43321 QAT checkpoint. The timed layer profiles confirm INT8 execution in all 81 convolutions and the classifier matrix multiply at each batch size. Pooling used FP32. Storing all 82 weight scales as constants preserved CPU ONNX logits on all 688 validation images. Job 53287 evaluated the saved engines on real SEM images. The Q/DQ engine retained 682/688 correct predictions, compared with 683/688 for trained PyTorch QAT. The throughput difference is from one paired run.

### Run the matched eager and compiled benchmark

On a CUDA compute node, check out the measured revision and install the package in the active environment. Run from the repository root. Replace the checkpoint path with the authorized CE student checkpoint from job 41659. These examples time synthetic model inputs and do not open the held-out split.

```bash
git checkout 7b8a6aa406ed56c7f135c949b35459073794f64e
python -m pip install -e ".[export,dev]"
export CE_CKPT=/absolute/path/to/semdefect_diag_20261123_seed42_j41659_student_ce/best.pt
test -r "$CE_CKPT" || { echo "Set CE_CKPT to the job 41659 CE checkpoint."; exit 1; }

for backend in eager compile; do
  python -m semdefect.bench.harness \
    --backend "$backend" --model-kind student --model-name efficientnet_b0 \
    --ckpt "$CE_CKPT" --device cuda --precision fp32 --tf32 off \
    --img-size 224 --batch-sizes 1 --warmup 20 --iters 100 \
    --memory-scope torch_allocator --run-name "ce_b1_${backend}"
done
```

Read `results/ce_b1_eager/bench.csv` and `results/ce_b1_compile/bench.csv` for p50, p99, throughput and allocator-scoped memory. This is an example of one matched benchmark pair; the reported results aggregate three recorded job pairs. The figure does not include compilation, preprocessing, or host-to-device transfers.

### Train, distill, quantize and export

Real-data defaults come from `semdefect.common.paths` (data under `data_real/carinthia`, split `splits/carinthia_seed42.json`). Override any config key with `--set key=value`. None of these commands read the test split unless `--eval-test` is passed.

```bash
# Teacher fine-tune (DINOv2 ViT-B/14, 224 px; class_balanced: false in the config)
PYTHONPATH=src python -m semdefect.teacher.train --config configs/teacher_dinov2.yaml --set run_name=teacher --set results_dir=results

# CE student: the distillation loop with alpha 0 (no KD term), unweighted CE as in the Runpod retrain
PYTHONPATH=src python -m semdefect.distill.train --config configs/distill_effb0.yaml \
  --teacher-ckpt results/teacher/best.pt --set alpha=0.0 --set class_weights=null --set run_name=student_ce

# KD student (config defaults: T=4, alpha=0.7, class_weights=balanced) and the T x alpha sweep
PYTHONPATH=src python -m semdefect.distill.train --config configs/distill_effb0.yaml \
  --teacher-ckpt results/teacher/best.pt --set run_name=student_kd
PYTHONPATH=src python -m semdefect.distill.train --config configs/distill_effb0.yaml \
  --teacher-ckpt results/teacher/best.pt --sweep --temperatures 2,4,8 --alphas 0.5,0.7,0.9

# Quantization (writes under --export-dir, default results/export_effb0)
Q="--student-ckpt results/student_ce/best.pt --img-size 224 --seed 42 --n-calib 512"
PYTHONPATH=src python -m semdefect.quant.cli calib-ids $Q        # calibration ids, train split only
PYTHONPATH=src python -m semdefect.quant.cli export-fp32 --student-ckpt results/student_ce/best.pt
PYTHONPATH=src python -m semdefect.quant.cli ptq-export $Q       # student_qdq_ptq.onnx
PYTHONPATH=src python -m semdefect.quant.cli qat-train $Q --steps 300 --lr 1e-4 --batch-size 32 --device cuda
PYTHONPATH=src python -m semdefect.quant.cli qat-export          # student_qdq_qat.onnx
PYTHONPATH=src python scripts/eval_onnx.py --onnx results/export_effb0/student_qdq_qat.onnx --split val --label qat_trained

# TensorRT engines (fixed shapes, batch 1 and 64; needs the tensorrt Python package and a GPU)
python scripts/closeout/build_trt_engines.py results/export_effb0/student_fp32.onnx \
  results/export_effb0/student_qdq_qat.onnx results/trt
```

The frozen one-shot held-out evaluation (job 43337) is archived for reference only: [`docs/closeout/burst/frozen-eval/frozen_eval.py`](docs/closeout/burst/frozen-eval/frozen_eval.py) and its sbatch launcher. It fails closed without the approval token and manifest hash, and the test split is already opened, so it is not meant to be rerun.

### Close the proposal gaps on one A100

`scripts/closeout/gpu_gapfill.sh` runs the remaining GPU items in one allocation and writes everything to `results/gapfill_<date>/`. Steps can be run one at a time; the held-out test split is never read.

```bash
# NYU Burst (reuses the job 41659 checkpoints, data and TensorRT container under $SCRATCH)
bash scripts/closeout/gpu_gapfill.sh                 # all steps: mem ort trt nsys hires native demo
bash scripts/closeout/gpu_gapfill.sh mem hires       # only the memory re-test and the high-res sweep

# Any other A100 (e.g. Runpod): fetch Carinthia from Zenodo and retrain the teacher and CE student first
SITE=runpod RETRAIN=1 HF_HUB_OFFLINE=0 DATA_ROOT=/workspace/data/carinthia \
  CSV=/workspace/data/carinthia/data/carinthia.csv bash scripts/closeout/gpu_gapfill.sh mem
```

The high-resolution training benchmark can also run on its own (one A100; `--smoke` checks the code path on a CPU):

```bash
PYTHONPATH=src python scripts/closeout/hires_train_bench.py --out results/hires_train_bench
PYTHONPATH=src python scripts/closeout/hires_train_bench.py --smoke --out results/hires_smoke
```

It times one training step of the teacher at 224, 518 and 1022 px for FP32 math attention, BF16 math, BF16 FlashAttention and BF16 FlashAttention with gradient checkpointing, records peak memory and the largest batch that fits, and fails if the profiler does not show the requested attention kernel in every block.

### Laptop CPU demo

```bash
PYTHONPATH=src python scripts/demo/app.py --bundle path/to/demo_bundle   # http://127.0.0.1:7860
PYTHONPATH=src python scripts/demo/app.py --smoke --headless-check       # code-path check, random weights
PYTHONPATH=src python scripts/demo/render_video.py --bundle path/to/demo_bundle --out demo.mp4   # recorded demo video
```

The recorded demo (36 validation images, laptop CPU) showed the student about 20× faster than the teacher at median latency, with 100% teacher–student agreement. A separate 40-image headless run measured 12.9 ms vs 255 ms per image (19.8×; `docs/closeout/gapfill/laptop_demo_headless_40.json`).

See [scripts/demo/README.md](scripts/demo/README.md).

**Change from the proposal (§7).** The proposal planned an A100 demo of the FP32 teacher against the INT8 TensorRT student. The built demo runs on a laptop CPU: PyTorch FP32 teacher against the FP32 student in ONNX Runtime (CPU execution provider). Two reasons. The INT8 engine failed strict parity (687/688 predictions matched, maximum logit difference 17.2076, job 53287) and has no held-out score, so we do not show it as the deployed model. And the laptop CPU was the proposal's edge target, so the demo shows the deployment case the study was about.

## Data and license

- **Dataset:** Carinthia dataset, Zenodo record [10715190](https://zenodo.org/records/10715190), DOI [10.5281/zenodo.10715190](https://doi.org/10.5281/zenodo.10715190), published 2024-02-27. SEM images of defects on one production layer of unstructured semiconductor wafers: 4,591 grayscale 480 × 480 JPEGs, six classes.
- **Creators:** Kofler, Strauß and Zernig (KAI - Kompetenzzentrum Automobil- und Industrieelektronik GmbH); Lazaro Garcia (Infineon Technologies Dresden); Boxleitner, Mayr, Dicillia-Kovatsch and Dohr (Infineon Technologies Austria).
- **License:** CC BY 4.0. Attribute the creators and cite the record when reusing the data or our derived results. The images are not redistributed in this repository; download `data.zip` from the record.
- **Citation:** Kofler, C., Strauß, S., Zernig, A., Lazaro Garcia, E., Boxleitner, M., Mayr, B., Dicillia-Kovatsch, I., Dohr, C. A. (2024). *Carinthia dataset* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10715190
- **Code license:** not chosen yet (open decision for the team); no LICENSE file is included.
- **Leakage check:** a linear probe on image edge strips (train split only, 1,000 bootstraps) found no evidence of border-specific leakage after the 4 px crop: class 6 vs rest AUC 0.993 [0.987, 0.997] on the right strip vs 0.986 on the left control, paired difference +0.007 [-0.005, +0.022]. The uncropped positive control scored 1.000. This is not proof of no leakage, and the bottom strip was flagged by the probe's rule (likely content). Output: [`results/real_data_2026-11-03/leak_probe.log`](results/real_data_2026-11-03/leak_probe.log), [`leak_probe.json`](results/real_data_2026-11-03/leak_probe.json).

### Class imbalance

Class c3 is 87% of the images; c2 and c5 have 8 and 4 images. Class weighting differs between runs, so it is stated per run:

- **Teacher:** inverse-frequency class weights (`train.class_balanced: true`) collapsed the first A100 teacher run (2.9% best-epoch validation accuracy, below the 87.4% majority baseline; Nov 13, `results/a100_2026-11-13/README.md`). `configs/teacher_dinov2.yaml` now sets `class_balanced: false`.
- **Archived students (job 41659):** the class-weight setting used for the CE and KD students is not recorded in the archived evidence bundles.
- **Runpod CE retrain:** `alpha=0.0` and `class_weights=null` (unweighted CE), set on the command line in `scripts/closeout/gpu_gapfill.sh`.
- **Config default:** `configs/distill_effb0.yaml` defaults to `class_weights: balanced`, which differs from the Runpod CE retrain. Pass `--set class_weights=null` to match it.

The primary metric is four-class macro-F1 (c1, c3, c4, c6) because c2 and c5 have one validation and one test image each.

## Positioning and references

Prior SEM defect-classification work reports accuracy. Huang et al. compare supervised and semi-supervised vision transformers on SEM defect images. This project keeps accuracy as a constraint (≤1 point four-class macro-F1 loss) and studies speed, memory, hardware behavior and deployment: distilling a ViT teacher into a CNN student, quantization, compilation and TensorRT engines, roofline and kernel analysis on an A100, and a laptop CPU deployment. Cross-architecture distillation (ViT teacher to CNN student) follows the setting studied by Hao et al.

1. Huang et al., "Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers," ASMC 2025. arXiv:2506.03345, DOI [10.1109/ASMC64512.2025.11010396](https://doi.org/10.1109/ASMC64512.2025.11010396).
2. Hao et al., "One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation," NeurIPS 2023. arXiv:2310.19444.
3. Carinthia dataset, Zenodo, DOI 10.5281/zenodo.10715190 (see [Data and license](#data-and-license)).

## Contributions

From the midpoint checkpoint (§5) and the git history. Items marked *(confirm with team)* are not recorded in either source.

| Member | Contributions |
|---|---|
| Al-Zayed Al-Hassan | Repository, conventions and all pipeline code (data, teacher, distillation, quantization, export, benchmark harness) with the CPU test suite; synthetic end-to-end run; Carinthia download, verification, border-leak finding, split and leak probe; first midpoint draft; closeout evidence, Burst jobs 43136–53287 and their documentation *(confirm with team)*; final presentation PDF. |
| Sharvin Gavad | Project-ideas list the proposal came from; Nov 7 progress review; NYU HPC (Greene) A100 setup and run tooling; first teacher training, profiling and benchmark on the A100; diagnosed the class-weight collapse and turned off teacher class weights; midpoint checkpoint; teacher rerun and high-resolution milestone owner; closeout figures, gap-fill runbook, high-res training bench and laptop CPU demo *(confirm with team)*. |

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
scripts/closeout/   results table + figures, one-A100 gap-fill runbook, high-res training bench, TRT engine builder
scripts/demo/       laptop CPU demo: app.py (Gradio app), wafer_ui.py (light wafer-map UI), render_video.py (recorded MP4)
docs/closeout/      final results, evidence bundles, figures, burst launchers, presentation
scripts/            local helper scripts (dataset verification etc.)
tests/              CPU-only pytest suite on synthetic data
docs/               conventions, dataset notes, plan, briefs, midpoint report template
results/            metrics.json / bench.csv per run (git-ignored except summaries)
```

## Setup

```
pip install -e ".[export,dev]"           # core + ONNX export + tests
pip install -e ".[figures]"               # matplotlib for scripts/closeout figures
pip install -e ".[demo]"                  # gradio for scripts/demo/app.py
pip install -e ".[nvml]"                  # nvidia-ml-py for --memory-scope nvml_process
pytest
```

On Windows, `onnxruntime` 1.19.2 is the version verified for the demo; newer wheels failed DLL initialization on our laptop. For the ONNX Runtime CUDA benchmark on a CUDA 12 image, install `onnxruntime-gpu==1.22.0`; onnxruntime 1.32.0 expects CUDA 13 libraries and falls back to CPU.

Read `docs/CONVENTIONS.md` before editing, `docs/DATASET_NOTES.md` before touching data, and `docs/PLAN.md`
for the original schedule and Nov 13 midpoint checklist. The milestone table above supersedes that historical snapshot.
