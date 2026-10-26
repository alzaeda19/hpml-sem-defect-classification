# Benchmark protocol (workstream 5)

Every throughput or latency number in the report comes from `semdefect.bench.harness`
run under this protocol. A number measured any other way does not go in the table.

## 1. Measurement rules

| Rule | Value | Why |
| --- | --- | --- |
| Preprocessing | Identical for every backend: the data module's eval transform (resize to `img_size`, right-edge crop of 4 px, grayscale replicated to 3 channels, normalisation). The harness itself feeds a fixed random tensor of the same shape, so preprocessing cost is excluded from latency and measured once separately | A backend that is "fast" because it skips the crop is not comparable |
| Input | One `torch.randn(B, 3, img_size, img_size)` tensor per batch size, generated from `--seed` (default 0) on CPU and moved to the device once. The same tensor is used for warmup and every timed iteration | Removes data loading and H2D copies from the number; random input exercises the same kernels as real images |
| Resolution | `img_size = 224` for the main table (teacher ViT-B/14 at 224 = 256 patches). The resolution sweep uses 128, 224, 384, 512 and is reported separately | |
| Batch sizes | 1, 2, 4, 8, 16, 32, 64 | Batch 1 is the inline-inspection latency case; 64 approaches the throughput ceiling |
| Warmup | 20 untimed forward passes per batch size | cuDNN autotune, allocator growth, torch.compile / TensorRT EP graph builds all happen here |
| Timed iterations | 100 per batch size | Enough for a stable p99 |
| Synchronize rule | On CUDA: `torch.cuda.synchronize()` immediately before `t0` and immediately after the call, every iteration, so each sample is the wall time of the full kernel sequence. On CPU: `time.perf_counter()` around the call | Without the trailing sync you time the launch, not the work |
| Percentiles | `numpy.percentile(latencies_ms, q)` with the default linear interpolation over the 100 samples; p99 is therefore interpolated between the 99th and 100th sorted values | Stated so that another tool's p99 can be compared |
| Throughput | `images_per_sec = batch_size / (p50_ms / 1000)` | Median, not mean, so one straggler does not move it |
| Memory | `torch.cuda.reset_peak_memory_stats()` at the start of each batch size, `torch.cuda.max_memory_allocated()` after the timed loop; reported in MiB. 0 on CPU with the note `cpu: peak_mem_mb not measured (0)`. ORT and TensorRT allocate outside the torch allocator, so their `peak_mem_mb` only covers the torch-side input/output tensors; the note column says so when it matters | |
| Model size | Size of the file passed to `--ckpt` / `--onnx` / `--engine` on disk in MiB; for an in-memory module, parameters + buffers bytes | |
| Threads | `OMP_NUM_THREADS = SLURM_CPUS_PER_TASK` (8) on the cluster. On the 2-core dev box set `torch.set_num_threads(1)` (two OMP threads spin-wait there and are 30x slower) | |
| Clocks | Nothing is locked (no root on the cluster). Note the GPU name and driver from `bench_meta.json`, run every backend in the same job so they share the thermal and co-tenant conditions, and rerun the sweep if `p99 / p50 > 3` on any row | |
| Repeats | Final table numbers are the median of 3 separate job submissions | Shared nodes are noisy |

## 2. Parity check (mandatory)

A backend row is only admissible if `run_parity(eager_fp32, candidate, x, atol)` has
been run on the same checkpoint and the result is stored next to the row's
`bench.csv` as `parity.json`. Tolerances:

| Candidate | atol on logits | top-1 agreement | Also required |
| --- | --- | --- | --- |
| torch.compile, ORT CUDA (fp32) | 1e-3 | 100 % | nothing else |
| BF16 / FP16 autocast, ORT TensorRT EP, TensorRT fp16 | 0.1 (logits are not expected to match) | >= 99 % on 64 random inputs | full-test-set macro-F1 within 1.0 point of the FP32 student (from WS4's eval) |
| INT8 (PTQ or QAT) | not meaningful | report only | full-test-set macro-F1 within 1.0 point |

The CLI flag `--parity-against-eager` runs the check on 64 seeded random images and
writes `parity.json`. For the reduced-precision rows the real-image macro-F1 from the
quant workstream's evaluation is the number that decides admissibility; the random-image
check only catches broken exports (wrong input layout, missing normalisation, NaNs).

## 3. `bench.csv` columns (exact order, shared contract)

| Column | Type | Definition |
| --- | --- | --- |
| `backend` | str | `eager`, `compile`, `ort`, `trt` |
| `provider` | str | what actually ran: `cuda` / `cpu` for eager; `cuda/inductor:<mode>` for compile; the first entry of `session.get_providers()` for ORT (`CUDAExecutionProvider`, `TensorrtExecutionProvider`, `CPUExecutionProvider`); `tensorrt-<version>` for trt |
| `precision` | str | `fp32`, `tf32`, `bf16`, `fp16`, `int8`; for ORT/TRT it is the label of the exported graph, for eager it is the autocast dtype actually used (a CPU run that asked for bf16 reports `fp32` plus a note) |
| `batch_size` | int | images per forward call |
| `img_size` | int | spatial size (square) |
| `warmup` | int | untimed passes before timing |
| `iters` | int | timed passes |
| `latency_p50_ms` | float | median per-call latency for the whole batch, ms |
| `latency_p90_ms` | float | 90th percentile, ms |
| `latency_p99_ms` | float | 99th percentile, ms |
| `images_per_sec` | float | `batch_size / p50 seconds` |
| `peak_mem_mb` | float | `torch.cuda.max_memory_allocated()` in MiB after a reset per batch size; 0 on CPU |
| `model_size_mb` | float | file size on disk (checkpoint, ONNX or engine) in MiB |
| `device` | str | `cuda`, `cuda:0`, `cpu` |
| `notes` | str | free text joined with `; `: fallbacks, compile time, missing providers, `FAILED <Error>` when a batch size did not run (its latency columns are NaN) |

`bench_meta.json` sits next to every `bench.csv` with torch / CUDA / cuDNN / ORT / TensorRT
versions, GPU name, driver version, CPU model, git commit, the CLI arguments and the
seed. `bench_latencies.json` keeps the raw per-call latencies so percentiles can be
recomputed.

## 4. What goes in the final results table

One table, one row per optimisation step, so that the reader sees what each step
bought. Each row is copied from one `bench.csv` at batch 1 and at batch 64 (the two
batch sizes that matter: inline latency and throughput ceiling), plus the accuracy
columns from the corresponding `metrics.json`:

| Row | Model | Backend / precision | macro-F1 (6 cls) | macro-F1 (4 cls) | p50 ms @ bs1 | p99 ms @ bs1 | img/s @ bs64 | peak MiB @ bs64 | size MiB | speedup vs row 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Teacher DINOv2 ViT-B/14 | eager fp32 | | | | | | | | 1.0x |
| 2 | Student (distilled) | eager fp32 | | | | | | | | |
| 3 | Student | eager bf16 + channels_last | | | | | | | | |
| 4 | Student | torch.compile | | | | | | | | |
| 5 | Student | ONNX Runtime CUDA fp32 | | | | | | | | |
| 6 | Student | TensorRT fp16 | | | | | | | | |
| 7 | Student | TensorRT int8 (PTQ) | | | | | | | | |
| 8 | Student | ONNX Runtime CPU, laptop | | | | | n/a | n/a | | |

"Speedup" is `images_per_sec @ bs64` relative to row 1; the 10x target is judged on
that column. Latency at batch 1 is reported alongside because the inline use case is
latency-bound. Every row must have a `parity.json` (rows 3 to 8) and a `metrics.json`.
The full sweep (all seven batch sizes) goes in the appendix as the merged
`bench_all.csv`, and the roofline plot places rows 1, 2 and 6 at batch 64.

## 5. Laptop CPU protocol

For the "runs on the inspection PC" argument the student is also measured on a laptop
CPU, not on the cluster:

* backend: ONNX Runtime, `CPUExecutionProvider`, graph optimisation level ALL;
* `--threads 4` (intra-op), `OMP_NUM_THREADS=4`;
* batch 1 only, `img_size 224`;
* warmup 20, iters 200 (CPU p99 is noisier);
* laptop on mains power, no other load, report the CPU model from `bench_meta.json`;
* report **p50 and p99 only** (no throughput, no memory); three runs, take the median run.

Command:

```
python -m semdefect.bench.harness --backend ort --onnx results/export/student_fp32.onnx \
    --providers CPUExecutionProvider --threads 4 --batch-sizes 1 --img-size 224 \
    --warmup 20 --iters 200 --device cpu --run-name laptop_cpu_student
```

An INT8 ONNX (ORT static quantisation, from WS4) is run with the same command and
goes in the same row group.

## 6. Nsight Systems

`scripts/slurm/bench_nsys.sbatch` wraps one harness invocation in
`nsys profile --trace=cuda,nvtx,osrt --stats=true`. Numbers from a profiled run are
NOT reported as latency; only the kernel-time breakdown (`cuda_gpu_kern_sum`) is used,
to show where the student spends its time (depthwise convs vs. pointwise GEMMs vs.
elementwise) and to justify the fusion that TensorRT / torch.compile provide.

## 7. Roofline

`semdefect.bench.roofline` counts FLOPs (2 x MACs, hook counter unless fvcore / thop
is installed; the report states which) and estimates bytes (weights + every leaf
module's input read and output written at the run's dtype). A point is
`(intensity = FLOPs / bytes, achieved = FLOPs / p50 seconds)` for one batch-64 call.
The A100 roofs use the datasheet peaks (FP32 19.5, TF32 156, BF16/FP16 312 TFLOPS,
INT8 624 TOPS; HBM 1555 GB/s on the 40 GB part, 2039 GB/s on the 80 GB part; pick the
table entry that matches `gpu_name` in `bench_meta.json`).
