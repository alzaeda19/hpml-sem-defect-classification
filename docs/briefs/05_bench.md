# Workstream 5 brief: benchmark harness, roofline and hardware analysis

## Existing status (2026-10-26)

Implemented and tested on the CPU-only dev box (torch 2.14 CPU, onnxruntime 1.29,
no CUDA, no TensorRT):

| File | What it does | Tested here |
| --- | --- | --- |
| `src/semdefect/bench/backends.py` | `Runner` interface; `TorchEagerRunner` (fp32, bf16/fp16 autocast on CUDA, channels_last), `TorchCompileRunner` (mode configurable, catches compile failures and records them in notes, falls back to eager), `OnnxRuntimeRunner` (provider list, records the provider that actually ran, intra-op threads), `TensorRTRunner` (lazy `tensorrt` import, `NotAvailable` when missing, torch-tensor bindings, `execute_async_v3`) | eager, compile (tiny net, inductor CPU), ORT CPU; TensorRT only the `NotAvailable` path |
| `src/semdefect/bench/harness.py` | `run_benchmark` (fixed seeded input, warmup, synchronize rule, p50/p90/p99, images/s, peak memory reset per batch size, model size, `bench.csv` with the 15 contract columns, `bench_meta.json`, `bench_latencies.json`), `run_parity` (max abs logit diff, top-1 agreement), `load_model` (lazy WS2/WS3 factories with timm fallback), CLI | yes, resnet18 at 32 px |
| `src/semdefect/bench/roofline.py` | `count_flops` (fvcore, thop, or hook counter: Conv2d incl. grouped, Linear, attention matmuls), `estimate_bytes`, `roofline_point`, `HARDWARE` table for A100 40/80 GB, `plot_roofline` (lazy matplotlib) | yes, hand-checked conv/linear counts, plot writes a PNG |
| `scripts/slurm/bench_all.sbatch` | teacher eager fp32; student eager fp32 / bf16 / compile (default, max-autotune) / ORT CUDA / ORT TRT EP / native TRT at batches 1 to 64, parity for each, merged `bench_all.csv` | not submitted |
| `scripts/slurm/bench_nsys.sbatch` | one invocation under `nsys profile --trace=cuda,nvtx,osrt --stats=true` plus kernel / API summaries | not submitted |
| `docs/BENCH_PROTOCOL.md` | measurement rules, parity tolerances, column definitions, results-table format, laptop CPU protocol | n/a |

Test command: `python3 -m pytest tests/test_bench_*.py -q` (22 tests, about 30 s on the dev box).

## Dependencies

| Need | From | Status |
| --- | --- | --- |
| `semdefect.teacher.build_teacher(name, num_classes)` and a teacher checkpoint (`results/teacher/best.pt`, state_dict) | WS2 | not yet available; harness falls back to `timm.create_model(pretrained=False)` so the sweep still runs with random weights (timing is valid, accuracy columns are not) |
| `semdefect.distill.build_student(name, num_classes)` and a student checkpoint (`results/distill/best.pt`) | WS3 | same fallback |
| Student ONNX (`results/export/student_fp32.onnx`, dynamic batch axis, input `[B,3,224,224]` float32 already normalised) and TensorRT engine(s) (`student_fp16.engine`, `student_int8.engine`, built for batch 1 to 64 via an optimisation profile) | WS4 | the ORT runner reads the first input / output names from the graph, so names do not matter; the TRT runner assumes exactly one input and one output tensor |
| Eval transform (resize, 4 px right-edge crop, 3-channel replicate, normalise) to compute the "preprocessing cost" line | WS1 | the harness does not call it; preprocessing is timed once separately |
| One A100 node (`--gres=gpu:a100:1`), modules for CUDA 12.x, cuDNN, TensorRT, a conda env with `onnxruntime-gpu` and `tensorrt` | cluster | module names in the sbatch files are placeholders |

Interface notes: none needed so far; the bench package only consumes the two factory
functions named in `docs/CONVENTIONS.md`.

## Outputs

* `results/bench_<date>/<run>/bench.csv`, `bench_meta.json`, `bench_latencies.json`, `parity.json` per backend run.
* `results/bench_<date>/bench_all.csv` (merged, one row per backend x batch size).
* `results/bench_<date>/roofline.png` (teacher fp32, student fp32, student TRT fp16 at batch 64 on the A100 roofs).
* `results/bench_nsys_<date>/*.nsys-rep` plus `cuda_gpu_kern_sum` / `cuda_api_sum` CSVs.
* `results/laptop_cpu_student/bench.csv` (p50 / p99 at batch 1, 4 threads).
* The single results table in the report (format in `docs/BENCH_PROTOCOL.md`, section 4).

## Acceptance tests

1. `tests/test_bench_harness.py`: eager runner on resnet18 at 32 px, batch sizes (1, 2), warmup 2, iters 3: `bench.csv` has exactly the 15 columns in order, 2 rows, `p99 >= p90 >= p50 > 0`, `images_per_sec > 0`, `bench_meta.json` has torch version, CUDA version, GPU name, driver, CPU model, git commit; percentile math; parity passes on identical runners and fails on a shifted model; a failing batch size is recorded as a `FAILED` note rather than raised.
2. `tests/test_bench_backends.py`: compile runner runs or reports the failure in notes without raising; ORT CPU on a resnet18 ONNX exported in the test matches eager within 1e-3 (max abs logit diff) with 100 % top-1 agreement; unavailable ORT providers are noted and the actual provider is recorded; `TensorRTRunner.prepare` raises `NotAvailable` here and becomes a `FAILED NotAvailable` row through `run_benchmark`.
3. `tests/test_bench_roofline.py`: hook counter equals the hand computation for a single conv (55,296 MACs at 16 px), depthwise conv and linear; byte estimate equals the hand computation and halves at fp16; `roofline_point` returns achieved GFLOPS, intensity, bound and efficiency against the A100 table; `plot_roofline` writes a PNG with matplotlib and skips with a message without it.
4. On the A100 (manual, after WS2 to WS4 deliver): every student backend row has `parity.json` with `passed: true` (fp32 backends) or top-1 agreement >= 99 % (reduced precision), and `p99 / p50 < 3` on every row.

## Midpoint deliverable (Nov 13)

* `bench.csv` for teacher FP32 eager and student FP32 eager at batches 1, 2, 4, 8, 16, 32, 64 on one A100, each with `bench_meta.json`, and `parity.json` for the student against its own eager run through ORT CUDA (proves the export path).
* One roofline plot with the two models placed at batch 64 on the A100-40GB (or 80GB, whichever `gpu_name` says) fp32 and bf16 roofs, with the FLOP counter named.
* Laptop CPU p50 / p99 at batch 1 for the student via ONNX Runtime, 4 threads.
* A first version of the single results table with rows 1, 2 and 8 filled.

If WS2/WS3 checkpoints are late, the midpoint numbers are produced with
`pretrained=False` weights and labelled "timing only, random weights" (timing does not
depend on the weights; parity still holds because both runners share the same weights).

## Risks

| Risk | Mitigation |
| --- | --- |
| `TensorRTRunner` is untested here (no CUDA, no `tensorrt`); the `execute_async_v3` / `set_tensor_address` path may need adjusting for the cluster's TensorRT version | First A100 session: run `run_parity` against eager before anything else; fall back to the ORT TensorRT EP row if the native runner cannot be fixed in one session |
| `torch.compile` first-call cost (about a minute for resnet18 on the 2-core dev box, tens of seconds per batch size on the A100 since shapes are static) and occasional inductor failures | `prepare` pays the compile cost before warmup and records `compile_time_s` in notes; failures become a note plus eager fallback, so the sweep never aborts |
| Noisy shared GPU nodes (co-tenants, clocks not lockable) | Same job for every backend, median of 3 submissions, rerun when `p99 / p50 > 3`, record GPU and driver in meta |
| ORT / TensorRT memory is outside the torch allocator, so `peak_mem_mb` under-reports for those rows | Documented in the protocol; add `nvidia-smi --query-gpu=memory.used` sampling in the sbatch if the number is needed |
| 2-thread OMP spin-wait on the dev box made CPU timings 30x slower until `torch.set_num_threads(1)` | Tests pin one thread; the laptop protocol pins four and sets `OMP_NUM_THREADS` explicitly |

## Owner suggestion

* Zayed: harness, backends, sbatch runs on the A100, parity checks, results table (Nov 17 to Nov 30).
* Sharvin: roofline (FLOP / byte counts for teacher and student, plot, bound analysis), nsys kernel breakdown write-up (Dec 1 to Dec 7).
