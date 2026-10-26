# Workstream 4 brief: quantization (PTQ, QAT) and export (ONNX, TensorRT)

## Existing status (2026-10-26)

Code in `src/semdefect/quant/` is written and tested on the CPU-only development box
(10 tests, `python3 -m pytest tests/test_quant_*.py -q` gives `10 passed`). What exists:

- `ptq_cpu`: FX post-training static quantization (fbgemm / x86), returns the CPU INT8 model
  plus calibration stats. `compare_fp32_int8`: per-class F1 for both models and the macro-F1
  drop in points, using `semdefect.common.metrics`.
- `prepare_qat` / `convert_qat`: FX graph-mode QAT with an eager fallback; the path used is
  printed and readable with `qat_path(model)`. `prepare_for_export` freezes the FX model so it
  exports with Q/DQ nodes.
- `insert_fake_quant` / `calibrate_fake_quant`: backend-independent fake quant (per-channel
  int8 weights, per-tensor activations) that trains with STE and exports Q/DQ for TensorRT
  explicit INT8. Verified on efficientnet_b0 (SiLU, depthwise, squeeze-excite).
- `export_onnx`: legacy exporter first, dynamo second, onnx checker, ORT CPU parity, Q/DQ node
  count, dynamic batch. `build_trt_command`: trtexec string for fp32 / fp16 / int8.
  `onnxruntime_providers`: so the bench workstream can prove which EP ran.
- `scripts/slurm/quant_export_trt.sbatch`: export plus trtexec fp32 / fp16 / int8 on an A100.
  Not submitted.
- `docs/EXPORT_FEASIBILITY.md`: path table, what was verified here vs what needs an A100,
  pitfalls.

Nothing has run on a GPU. No TensorRT engine exists. No accuracy numbers exist because the
student checkpoint and real data are not available yet.

## Dependencies

- WS3 student checkpoint (`results/distill_*/best.pt`, loadable with
  `semdefect.distill.build_student(name, num_classes=6)`), plus the fp32 test-set report it was
  evaluated with, so the INT8 drop is measured against the same split.
- WS1 dataset module and split file (`semdefect.data.CarinthiaDataset`, `--split-file`) for
  calibration and evaluation loaders.
- A100 on Greene with TensorRT: either `module load cuda tensorrt` (versions to confirm) or the
  NGC TensorRT Singularity image with an overlay. The sbatch script carries both options.
- WS5 bench protocol: column names in `results/<run>/bench.csv` and the rule that each latency
  row names its runtime and execution provider.

## Outputs

- `results/quant_<run>/metrics.json`: fp32, PTQ-INT8 (CPU) and QAT-INT8 (CPU) reports with
  per-class F1, macro-F1 drops, calibration stats, backend, and the QAT path used.
- `results/quant_<run>/student_fp32.onnx`, `student_qdq.onnx`, `export.json`
  (exporter used, Q/DQ counts, ORT parity, providers).
- `results/quant_<run>/student_{fp32,fp16,int8_qdq}.plan` plus trtexec logs and
  `--exportTimes` JSON, produced on Greene.
- Updated `docs/EXPORT_FEASIBILITY.md` with the Greene result for each engine.

## Acceptance tests

- `tests/test_quant_qat.py`: QAT prepare (FX or eager, path reported), one SGD step, convert to
  CPU INT8 with [2,6] output; FX QAT model exports with Q/DQ; fake-quant efficientnet_b0 exports
  with more than zero Q/DQ nodes and matches ORT.
- `tests/test_quant_ptq.py`: PTQ on resnet18 with an 8-batch calibration loader returns int8
  modules, forward works, comparison helper returns `macro_f1_drop_points` and per-class deltas.
- `tests/test_quant_export.py`: fp32 resnet18 to ONNX, checker passes, ORT within 1e-3 of torch,
  dynamic batch 1 and 3, trtexec command contains `--int8` and the paths.
- Tests skip with a stated reason if the fbgemm engine is missing; they never pass silently.
- On Greene: `quant_export_trt.sbatch` exits 0 and writes three `.plan` files, or the log shows
  exactly which engine failed and why.

## Midpoint deliverable (Nov 13)

1. PTQ vs QAT accuracy table on the WS3 student, at least on CPU: fp32, PTQ-INT8, QAT-INT8
   (a few epochs of fine-tuning with fake quant), with macro-F1 over six classes and over the
   four populated classes, per-class F1, and per-class recovery (QAT minus PTQ). Labeled "CPU
   INT8 (torch.ao fbgemm), accuracy only".
2. An ONNX file of the student with Q/DQ nodes, verified by onnxruntime CPU (parity vs torch,
   node counts in `export.json`).
3. A TensorRT engine build attempted on Greene with the result recorded in
   `docs/EXPORT_FEASIBILITY.md`: fp32 / fp16 / int8 engine built or not, and if built, the
   trtexec mean latency at the opt batch. Failure is an acceptable midpoint result as long as the
   error and the next step are written down.

## Risks

- TensorRT availability on Greene. Mitigation: NGC container route, pulled on a login node
  before Nov 10.
- Explicit INT8 engines with per-channel depthwise Q/DQ and SiLU may leave layers in fp16
  (no INT8 speedup for those). Mitigation: read the `--verbose` layer precision log; try
  per-tensor weights (`insert_fake_quant(per_channel_weights=False)`) and compare.
- QAT on the tiny classes (2 and 5) can swing per-class F1 by whole points on one image.
  Mitigation: report the four-class macro-F1 as the headline per DATASET_NOTES.md, show the
  rare classes as counts.
- `torch.ao.quantization` is deprecated in torch 2.14. Mitigation: the export-grade path
  (`insert_fake_quant`) does not use it.
- The dynamo exporter is unavailable here (no `onnxscript`); if the legacy exporter breaks on
  mobilevit_s, install `onnxscript` on Greene and set `prefer_dynamo=True`.
- CPU INT8 latency gets quoted as a speedup. Mitigation: every table row names device and
  runtime; `onnxruntime_providers()` output is saved next to each benchmark.

## Owner suggestion

Zayed, Nov 3 to 16: PTQ vs QAT accuracy study on the student, fake-quant export, first Greene
engine attempt, midpoint table. Sharvin, Nov 17 to 30: TensorRT engine builds for all three
precisions, calibration-cache path for comparison, ORT TensorRT EP check, handing engines and
`export.json` to the bench workstream.
