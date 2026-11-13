# HPC run summary

- Host: `b-19-11`
- GPU: `NVIDIA A100-SXM4-40GB, 40960 MiB, 610.43.02`
- torch 2.15.0+cu132, CUDA build 13.2

## Stage status (latest attempt per stage)

| stage | status | seconds |
| --- | --- | --- |
| data | ok | 152 |
| weights | ok | 29 |
| preflight | ok | 23 |
| tests | ok | 115 |
| check | ok | 24 |
| teacher_smoke | ok | 28 |
| teacher | ok | 142 |
| teacher_profile | ok | 35 |
| teacher_bench | ok | 56 |

## Teacher (DINOv2 ViT-B/14, 224 px), validation split
- `teacher_gpu_smoke`: **val macro-F1 (4 classes) 0.253**, macro-F1 (6) 0.336, accuracy 0.022; best epoch 1/1; train time 15 s; device cuda
  - per-class F1: c1 0.67, c2 1.00, c3 0.00, c4 0.35, c5 0.00, c6_no_defect 0.00
- `teacher_dinov2_224`: **val macro-F1 (4 classes) 0.330**, macro-F1 (6) 0.387, accuracy 0.029; best epoch 5/15; train time 132 s; device cuda
  - per-class F1: c1 0.80, c2 1.00, c3 0.00, c4 0.00, c5 0.00, c6_no_defect 0.52

## Teacher inference profile (batch 32, 224 px)

| dtype | p50 ms/batch | p99 ms/batch | images/s | peak memory MB |
| --- | --- | --- | --- | --- |
| fp32 | 90.09 | 90.15 | 355.2 | 635 |
| bf16 | 13.55 | 13.63 | 2360.1 | 713 |

## Benchmarks (harness: 20 warm-up + 100 timed iterations, CUDA-synchronised)

**bench_teacher_dinov2_224**

| backend | precision | batch | p50 ms | p99 ms | images/s | peak MB | memory scope |
| --- | --- | --- | --- | --- | --- | --- | --- |
| eager | fp32 | 1 | 5.9106 | 6.9468 | 169.1870 | 474.0000 | nvml_process |
| eager | fp32 | 2 | 8.0586 | 8.1616 | 248.1823 | 470.0000 | nvml_process |
| eager | fp32 | 4 | 13.9597 | 14.0415 | 286.5386 | 518.0000 | nvml_process |
| eager | fp32 | 8 | 25.6505 | 25.7447 | 311.8854 | 556.0000 | nvml_process |
| eager | fp32 | 16 | 46.5323 | 46.6353 | 343.8474 | 664.0000 | nvml_process |
| eager | fp32 | 32 | 90.0966 | 90.1673 | 355.1745 | 856.0000 | nvml_process |
| eager | fp32 | 64 | 174.1620 | 174.2657 | 367.4740 | 1246.0000 | nvml_process |
- `bench_student_effb0`: not run
- `bench_student_effb0_compile`: not run

## Distillation (EfficientNet-B0 student), validation split
- `distill_effb0`: not run
- `distill_effb0_ce_only`: not run

## PTQ vs QAT (exported ONNX graphs scored on the validation split, ONNX Runtime CPU)
- not run

_Speed numbers above are real A100 measurements only if the GPU line says A100. INT8 TensorRT engines are not part of this run yet._
