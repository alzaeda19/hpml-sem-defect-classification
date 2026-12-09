Share of GPU kernel time by kernel-name class (heuristic on cuBLAS/cuDNN/TensorRT kernel names).

| profile | INT8 tensor core | FP16/BF16 tensor core | TF32 tensor core | FP32 / other (CUDA cores) |
|---|---|---|---|---|
| ce_bf16_b64 | 0.0 | 18.2 | 0.0 | 81.8 |
| ce_fp32_b1_compile | 0.0 | 0.0 | 0.0 | 100.0 |
| ce_fp32_b1_eager | 0.0 | 0.0 | 0.0 | 100.0 |
| ce_fp32_b64 | 0.0 | 0.0 | 0.0 | 100.0 |
| teacher_bf16_b64 | 0.0 | 51.8 | 0.0 | 48.2 |
| teacher_fp32_b64 | 0.0 | 0.0 | 0.0 | 100.0 |
| trt_fp32_b64 | 0.1 | 0.0 | 0.0 | 99.9 |
