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
