# Export and INT8 feasibility (workstream 4)

Verified 2026-10-26 on the development box: Linux, CPU only (2 threads), torch 2.14.1+cpu,
timm 1.0.30, onnx 1.23.2, onnxruntime 1.29.0 (CPU build). No CUDA, no TensorRT, no network.
Everything in the "requires A100" column is untested until someone runs
`scripts/slurm/quant_export_trt.sbatch` on Greene and records the result here.

## The one rule

CPU INT8 (torch.ao with the fbgemm / x86 / qnnpack engines) tells us how much accuracy
INT8 costs. It tells us nothing about GPU speed. The only evidence of GPU INT8
acceleration is a TensorRT engine (or ONNX Runtime with the TensorRT / CUDA execution
provider) timed on the A100. Every number in the midpoint and final report must be
labeled with the device and runtime it came from.

## Labelled workflow (2026-11-03)

`python -m semdefect.quant.cli <cmd>` (defaults: canonical paths in `semdefect.common.paths`), all
outputs under `results/export_effb0/`, each step with a JSON record and `provenance/<step>/provenance.json`:

| Step | Output | Label | What it is |
| --- | --- | --- | --- |
| `calib-ids` | `calibration_ids.json` | n/a | 512 (default) train-split file names, class-stratified (proportional, at least 1 per present class, largest remainder), `numpy.default_rng(seed)`; val/test names rejected; split sha256 recorded; file sha256 in provenance |
| `export-fp32` | `student_fp32.onnx` | `fp32` | strict load (`pretrained=False`, `load_state_strict`) of `results/distill_effb0/best.pt` |
| `ptq-export` | `student_qdq_ptq.onnx` | `ptq_calibrated` | `insert_fake_quant` + calibration on the fixed ids with `build_transforms(img, train=False)`, shuffle off, ZERO training steps. This is PTQ |
| `qat-train --steps N` | `qat_trained/best.pt` (key `qat_state_dict`, metadata: label, steps, best_step, loss, lr, calibration ids sha256) | `qat_trained` | the ptq_calibrated model fine-tuned N AdamW steps with the stated loss (`ce`, or `ce+kd` with the teacher), seeded batch order; selected on VAL macro_f1_4 over eval steps (step 0 excluded) |
| `fp32-control --steps N` | `fp32_control/best.pt` | `fp32_control` | same N, loss, lr, batch order and selection, no fake quant: separates quantization from extra training |
| `qat-export` | `student_qdq_qat.onnx` | `qat_trained` | strict load of the QAT checkpoint |
| `trt-commands` | stdout | n/a | the canonical trtexec commands (below) |

The comparison of interest is trained QAT vs matched PTQ; fp32 and fp32_control are context, and QAT
is not required to beat fp32. Accuracy of exported graphs: `scripts/eval_onnx.py` (onnxruntime, VAL by
default, `--split test` only for the final evaluation; writes `metrics.json` with macro_f1_4 and per-class
F1). `evaluate_trt_engine` / `eval_onnx.py --engine` exist but are UNTESTED here.

Engines (`semdefect.quant.export.canonical_engines`, built by `scripts/slurm/quant_export_trt.sbatch`):
`student_{fp32,fp16}_b64.engine` from `student_fp32.onnx`, `student_int8_ptq_b64.engine` from
`student_qdq_ptq.onnx`, `student_int8_qat_b64.engine` from `student_qdq_qat.onnx` (profile min 1, opt 64,
max 64), and the matching `_b1.engine` files (1/1/1). Always `.engine`, never `.plan`. fp32 engines use
`--noTF32`; INT8 engines use `--int8 --fp16` with the Q/DQ graph and no `--calib` (explicit quantization).

## Path table

| Path | Verified here | How verified | Requires A100 | Evidence of GPU INT8 acceleration | Fallback |
| --- | --- | --- | --- | --- | --- |
| PyTorch CPU PTQ (`ptq_cpu`, FX `prepare_fx` / `convert_fx`, fbgemm or x86) | Yes | resnet18, 8 random calibration batches, int8 modules present, forward gives [2,6], `compare_fp32_int8` returns per-class F1 and macro-F1 drop (`tests/test_quant_ptq.py`) | No | No (CPU accuracy study only) | x86 engine is the same kernels under a newer name; qnnpack fails on random-init nets (see pitfalls) |
| PyTorch QAT, torch.ao FX (`prepare_qat` / `convert_qat`) | Yes | resnet18 at 32 px and efficientnet_b0 at 64 px prepare via `prepare_qat_fx`, one SGD step runs, `convert_fx` gives CPU INT8 model with [2,6] output (`tests/test_quant_qat.py`) | No for training the fake-quant model (GPU helps for speed); the converted INT8 model is CPU only | No | Eager mode QuantStub/DeQuantStub wrapper (`force_eager=True` or automatic when FX raises); its converted INT8 model fails at forward on residual adds, so it is train/export only |
| PyTorch QAT fake-quant export (`prepare_for_export` on the FX model) | Yes | resnet18 FX QAT model exported with legacy exporter: 78 QuantizeLinear + 78 DequantizeLinear, checker passes, ORT CPU output matches torch | No | No by itself; the Q/DQ ONNX is the input to the TensorRT explicit path below | Backend-independent fake quant (next row) |
| Backend-independent fake quant (`insert_fake_quant` + `calibrate_fake_quant`) | Yes | efficientnet_b0 (SiLU, depthwise convs, squeeze-excite): 82 Conv2d/Linear wrapped, STE train step runs, export gives 164 Q + 164 DQ nodes, checker passes, ORT CPU output matches torch to 1e-10 | No | No by itself; this is the export-grade graph for TensorRT explicit INT8 | None needed; works on any nn.Module without tracing |
| ONNX export (`export_onnx`, opset 17, dynamic batch) | Yes | legacy exporter (`dynamo=False`) for resnet18 fp32, QAT and fake-quant graphs; ORT max abs diff 5e-8 (fp32), batch 1 and 3 accepted | No | n/a | dynamo exporter is tried second but is NOT available here (`onnxscript` not installed); install it on Greene if the legacy exporter breaks on a model |
| ONNX Runtime CPU EP | Yes | every exported model runs under `CPUExecutionProvider`; Q/DQ graphs run after scale scalarization (see pitfalls) | No | No | n/a |
| ONNX Runtime CUDA EP | No | needs `onnxruntime-gpu`; `onnxruntime_providers()` here returns `['AzureExecutionProvider', 'CPUExecutionProvider']` | Yes | Partial: CUDA EP runs Q/DQ graphs but mostly dequantizes to fp16/fp32 kernels; not a reliable INT8 speed signal | TensorRT EP or trtexec |
| ONNX Runtime TensorRT EP | No | needs `onnxruntime-gpu` built with TensorRT, or the NGC container | Yes | Yes, when the EP log shows the whole graph assigned to TensorRT with INT8 enabled | trtexec directly |
| trtexec INT8 with calibration cache (implicit quantization, fp32 ONNX + `--calib`) | No | command string only (`build_trt_command`, contains `--int8 --calib=...`); the cache must be built on Greene with polygraphy or an IInt8Calibrator over train images | Yes | Yes (engine timing on A100) | trtexec INT8 from Q/DQ |
| trtexec INT8 from Q/DQ (explicit quantization, fake-quant ONNX, `--int8` without `--calib`) | No | command string only; the Q/DQ ONNX input is verified here | Yes | Yes (engine timing on A100) | fp16 engine (`--fp16`) if INT8 layers are rejected; record which layers fell back from the `--verbose` log |

## Verified on CPU here vs untested (2026-11-03)

Verified (CPU, synthetic data, `tests/test_quant_*.py`): calibration id determinism / train-only /
stratification; calibration uses the eval transform; strict student loading with `pretrained=False`
and fail-closed key mismatch; ptq-export, qat-train, fp32-control, qat-export end to end with labels,
checkpoint key `qat_state_dict` and metadata; Q/DQ ONNX for PTQ and QAT; `eval_onnx.py` on VAL with
the CPU EP; `.engine` naming and b64 / b1 profiles in the generated trtexec commands; fake-quant
buffers now stay on the model's device (calibration on CUDA no longer mixes CPU constants; the CUDA
path itself is untested here). CPU EP accuracy of Q/DQ graphs is accuracy evidence only.

Untested (needs A100 + TensorRT): every trtexec build, INT8 engine accuracy (`evaluate_trt_engine`),
QAT training on CUDA, ORT CUDA / TensorRT EP. No real-data accuracy numbers exist from this workstream.

## What was actually run here (2026-10-26, historical)

```
python3 -m pytest tests/test_quant_*.py -q
10 passed, 11 warnings in 35.74s
```

Details behind the "Yes" entries:

- `prepare_qat_fx` + `convert_fx` with `get_default_qat_qconfig_mapping(backend, version=0)`
  works for fbgemm and x86. Version 1 (fused moving-average observers) fails inside
  `convert_fx` with `zero_point must be between quant_min and quant_max` on the classifier
  weight. `prepare_qat` therefore defaults to version 0.
- qnnpack: both QAT convert and PTQ convert fail on randomly initialised resnet18
  (`requantization scale must be finite and positive`, `scale ratio must be in [2**-14, 2**8)`).
  Those errors come from degenerate activation ranges in an untrained network; a trained
  checkpoint may pass, but qnnpack is an ARM-oriented engine and we have no reason to use it.
- efficientnet_b0 (timm 1.0.30) traces under FX QAT on this torch version: SiLU and
  depthwise convs did not break `prepare_qat_fx` or `convert_fx`. The eager fallback is still
  in place because other timm models (mobilevit_s with its attention reshapes) are likely to
  fail symbolic tracing.
- The converted CPU INT8 model from the eager fallback raises `NotImplementedError:
  aten::add.out ... QuantizedCPU` on resnet18's residual add, as expected without
  FloatFunctional rewrites. Eager is a training/export fallback, not a CPU INT8 fallback.
- ONNX Runtime CPU runs the fake-quant graphs. Without the scalarization pass ORT's Q/DQ
  fusion raises `QLinearAdd ... Scale and Zero-point must be a scalar`, because torch.ao
  stores per-tensor scales with shape [1]. `export_onnx` rewrites those initializers to
  0-d; the fake-quant modules in `qat.py` use 0-d buffers from the start.

## Known pitfalls

1. timm EfficientNet under FX QAT. SiLU is left as a float op between Q/DQ pairs by both
   paths; depthwise convs quantize per-channel on the output axis (groups == channels) which
   TensorRT supports. Squeeze-excite uses a sigmoid gate multiply; after `convert_fx` this
   becomes a quantized mul on CPU, and in ONNX it is a float Mul between DQ and Q. If the
   torch.ao FX path ever fails for a timm model, use `insert_fake_quant`, which does not trace.
2. Zero weights break per-channel fake quant. timm ResNets zero the last BN gamma of every
   block (`zero_init_last=True`), so a fresh resnet18 has all-zero fused Conv+BN weights and
   the per-channel scale is 0/0 = nan. Trained checkpoints are fine; tests pass
   `zero_init_last=False`. `prepare_qat` prints a warning when it sees non-finite scales.
3. Legacy vs dynamo exporter. torch 2.14 defaults to `dynamo=True`, which needs the
   `onnxscript` package (not installed here). `export_onnx` tries `dynamo=False` first and
   records `exporter="legacy"` or `"dynamo"` in the result. The legacy exporter has symbolics
   for `fake_quantize_per_tensor_affine` and `fake_quantize_per_channel_affine` (opset >= 13)
   and that is what produces the Q/DQ nodes. Observers must be disabled before export or the
   exporter fails on `aten::copy` from the running min/max update (`prepare_for_export` does this).
4. Opset. QuantizeLinear / DequantizeLinear with an `axis` attribute (per-channel) and int8
   zero points need opset >= 13. We export at 17. `export_onnx` warns below 13.
5. TensorRT explicit vs implicit quantization. If the ONNX graph contains Q/DQ nodes,
   TensorRT builds in explicit-precision mode: it uses the scales in the graph, ignores
   `--calib`, and places INT8 exactly where the Q/DQ pairs say. Without Q/DQ nodes, `--int8`
   means implicit quantization and needs a calibration cache; with neither cache nor Q/DQ,
   trtexec assigns random dynamic ranges, the timing is valid but the accuracy is garbage.
   `build_trt_command(qdq_in_graph=False, calib_cache=None)` warns about exactly this. Do not
   mix: never pass `--calib` with a Q/DQ graph.
6. torch.ao deprecation. torch 2.14 prints a DeprecationWarning that `torch.ao.quantization`
   is scheduled for removal in favour of torchao's pt2e API. It still works here; if Greene's
   torch is newer and drops it, the backend-independent `insert_fake_quant` path and
   `export_onnx` do not depend on it, only `ptq_cpu` / `prepare_qat` / `convert_qat` do.
7. Greene container route. TensorRT is not a module everyone has on Greene. The reliable
   route is the NGC `nvcr.io/nvidia/tensorrt:24.08-py3` image run with
   `singularity exec --nv` and an ext3 overlay holding the Python environment, which is what
   `scripts/slurm/quant_export_trt.sbatch` is written for (Option B). Option A (module load)
   is left in comments with placeholder versions that must be checked with `module avail`.
   Pull the image on a login node, not inside the job.
8. ORT provider honesty. `onnxruntime_providers()` returns what the installed wheel offers.
   The bench workstream should record it next to every latency number and refuse to label a
   run "GPU" unless `CUDAExecutionProvider` or `TensorrtExecutionProvider` was actually used
   (`session.get_providers()` after creation, not `get_available_providers()`).

## What could not be done here

- The trtexec builds in the old sbatch wrote `.plan` files with max batch 32; that is fixed (`.engine`, b64 + b1).
- No TensorRT engine was built, no INT8 GPU latency exists yet. The sbatch script and
  `build_trt_command` produce the exact commands; results go into this file after the first
  Greene run (success or failure, with the trtexec log excerpt).
- No ORT CUDA / TensorRT EP run.
- No calibration cache (needs real images on Greene plus polygraphy or a calibrator script).
- No accuracy numbers: the student checkpoint (WS3) and real data (WS1) do not exist yet, so
  the PTQ vs QAT comparison was only exercised on random weights and random inputs to prove
  the plumbing.
