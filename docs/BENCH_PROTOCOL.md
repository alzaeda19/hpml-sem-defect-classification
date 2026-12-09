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
| Memory | One declared scope per run, written to the `memory_scope` column of every row (`--memory-scope`, see section 1a). CPU rows: `not_measured_cpu`, `peak_mem_mb` = NaN | `torch.cuda.max_memory_allocated` does not see ONNX Runtime or TensorRT allocations |
| Numerics | `seed_everything(seed, deterministic_torch=False)`, `cudnn.benchmark=True` by default (`--cudnn-benchmark on|off`; `off` disables autotuning so peak memory excludes cuDNN autotune workspaces, used only for memory-isolation runs), `cudnn.deterministic=False`. TF32 is explicit: `--tf32 on|off` (default off) sets `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`, `float32_matmul_precision` and the ORT CUDA EP `use_tf32` option; with `on`, fp32 CUDA rows are labelled `tf32`. All flags as actually in effect are written to `bench_meta.json["numerics"]` and `provenance.json`. TensorRT fp32 engines are built with `--noTF32` | Deterministic cuDNN is a training reproducibility setting, not a deployment setting |
| Fail closed | Missing `--ckpt` / `--onnx` / `--engine` (or the parity data) exits 2 before anything runs; a checkpoint that does not match the model (strict load, `pretrained=False`, no timm fallback), a missing backend dependency, a GPU request (`--device cuda` or a CUDA / TensorRT EP) whose active ORT provider is CPU, or an unavailable memory scope exits 2; a run in which every batch size failed exits 3. A single failed batch size (for example OOM at 64) stays a row with NaN latencies and `FAILED <Error>` in `notes`. `bench_all.sbatch` exits 1 if any required run failed; optional runs are listed in `OPTIONAL_RUNS` | No silent CPU rows, no random-weight rows |
| Provenance | `provenance.json` per run (git commit, argv, host, Slurm job, versions, numerics flags, sha256 of the checkpoint, ONNX / engine and parity split file) | |
| Model size | Size of the file passed to `--ckpt` / `--onnx` / `--engine` on disk in MiB; for an in-memory module, parameters + buffers bytes | |
| Threads | `OMP_NUM_THREADS = SLURM_CPUS_PER_TASK` (8) on the cluster. On the 2-core dev box set `torch.set_num_threads(1)` (two OMP threads spin-wait there and are 30x slower) | |
| Clocks | Nothing is locked (no root on the cluster). Note the GPU name and driver from `bench_meta.json`, run every backend in the same job so they share the thermal and co-tenant conditions, and rerun the sweep if `p99 / p50 > 3` on any row | |
| Repeats | Final table numbers are the median of 3 separate job submissions | Shared nodes are noisy |

## 1a. Memory scope (the 4x memory target)

| `memory_scope` | Measured | Sees |
| --- | --- | --- |
| `nvml_process` | NVML per-process GPU memory (pynvml), sampled after every timed iteration outside the timed bracket; peak minus a baseline sampled once after CUDA context creation and before the first model / engine load | torch, ONNX Runtime and TensorRT allocations, plus cuDNN / cuBLAS workspaces created after the baseline. Exits 2 if NVML does not report this process |
| `torch_allocator` | `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()` per batch size | the PyTorch caching allocator only; ORT and TRT rows then cover only torch-side input/output tensors (a note says so) |
| `not_measured_cpu` | nothing (`peak_mem_mb` = NaN) | CPU runs |

`--memory-scope auto` picks `nvml_process` when pynvml imports, else `torch_allocator`. The 4x memory
target may only be judged on ONE declared scope applied to every row of the comparison (teacher and
student alike); `bench_all.sbatch` declares `MEM_SCOPE=nvml_process` for all rows. Mixing scopes, or
comparing a torch_allocator teacher row with an ORT / TRT student row, is not admissible.

## 2. Parity check (mandatory)

A backend row is only admissible if `run_parity(eager_fp32, candidate, x, atol)` has
been run on the same checkpoint and the result is stored next to the row's
`bench.csv` as `parity.json`. Tolerances:

| Candidate | atol on logits | top-1 agreement | Also required |
| --- | --- | --- | --- |
| torch.compile, ORT CUDA (fp32) | 1e-3 | 100 % | nothing else |
| BF16 / FP16 autocast, ORT TensorRT EP, TensorRT fp16 | 0.1 (logits are not expected to match) | >= 99 % on 64 random inputs | full-test-set macro-F1 within 1.0 point of the FP32 student (from WS4's eval) |
| INT8 (PTQ or QAT) | not meaningful | report only | full-test-set macro-F1 within 1.0 point |

`--parity-against-eager` runs the PRIMARY check on real dataset images: a seeded subset of
`--parity-n` (64) images from `--parity-split` (default `val`) of `--parity-csv` / `--parity-root` /
`--parity-split-file` (defaults: the canonical real data paths), with the eval transform. A
SECONDARY diagnostic on `N(0,1)` noise is also written, labelled `noise_N01`; it only catches broken
exports and never decides admissibility (for a BatchNorm network noise is far outside the training
distribution). `parity.json` holds `primary` and `secondary_noise_diagnostic`, each with max abs
diff, mean abs diff, relative diff (max abs diff / max |reference logit|), top-1 agreement and the
pass flag, plus the input split, split sha256 and file names. If the real data is missing the run
exits 2; `--parity-noise-only` exists for diagnostics and marks the row not admissible.
`scripts/parity_check.py` uses the same functions (CPU, ORT CPU EP and torch.compile). For INT8 rows
the macro-F1 from `scripts/eval_onnx.py` (VAL for selection, test once at the end) decides.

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
| `peak_mem_mb` | float | peak memory in MiB under `memory_scope` (section 1a); `nan` on CPU |
| `memory_scope` | str | `nvml_process`, `torch_allocator` or `not_measured_cpu` |
| `model_size_mb` | float | file size on disk (checkpoint, ONNX or engine) in MiB |
| `device` | str | `cuda`, `cuda:0`, `cpu` |
| `notes` | str | free text joined with `; `: compile time, `FAILED <Error>` when a batch size did not run (its latency columns are NaN), scope caveats |

`bench_meta.json` sits next to every `bench.csv` with torch / CUDA / cuDNN / ORT / TensorRT
versions, GPU name, driver version, CPU model, git commit, the CLI arguments, the seed,
the numerics flags, the memory scope (and NVML baseline) and input file hashes. `provenance.json`
sits next to it. `bench_latencies.json` keeps the raw per-call latencies so percentiles can be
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
| 6 | Student | TensorRT fp16 (`student_fp16_b64.engine`, bs1 from `_b1`) | | | | | | | | |
| 7 | Student | TensorRT int8 PTQ (`student_int8_ptq_*.engine`, label ptq_calibrated) | | | | | | | | |
| 7b | Student | TensorRT int8 trained QAT (`student_int8_qat_*.engine`, label qat_trained) | | | | | | | | |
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
python -m semdefect.bench.harness --backend ort --onnx results/export_effb0/student_fp32.onnx \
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

## 8. Engines and canonical inputs

Engines live in `results/export_effb0/` with the `.engine` suffix (the harness rejects anything else):
`student_{fp32,fp16,int8_ptq,int8_qat}_b64.engine` (profile min 1, opt 64, max 64; used for the
batch sweep) and `student_{...}_b1.engine` (min = opt = max = 1; batch-1 latency rows, parity batch 1).
Names and trtexec flags come from `semdefect.quant.export.canonical_engines`. `bench_all.sbatch` reads
`results/teacher_dinov2_224/best.pt`, `results/distill_effb0/best.pt` and `results/export_effb0/`.

## 9. Verified here vs requires the A100

Verified on the CPU dev box (tests `tests/test_bench_*.py`): CSV contract with `memory_scope`, strict
loading, exit codes 2 / 3, ProviderMismatch on the CPU-only ORT build, real-image parity on synthetic
images, numerics flags recorded, provenance, the NVML peak-minus-baseline arithmetic with a fake NVML.
NOT verified (no GPU, no pynvml, no TensorRT, no onnxruntime-gpu here): real NVML readings, the
CUDA / TensorRT EP paths and `use_tf32`, the native TensorRT runner and its profile check, every
GPU latency number. The first Greene run of `bench_all.sbatch` is the first test of those paths.
