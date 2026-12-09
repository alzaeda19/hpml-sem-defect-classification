GPU rows: NVIDIA A100-SXM4-80GB. CPU rows (scope not_measured_cpu) ran on the same host's CPU. Ratios compare with the teacher FP32 eager row of the same memory scope and batch.

| run | backend | precision | batch | p50 ms | p99 ms | img/s | peak MB | scope | teacher/this memory | this/teacher img/s | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 1 | 9.7235 | 10.8384 | 102.8 | 32 | torch_allocator | 10.84x | 0.53x | cudnn_benchmark=off; compile_time_s=8.49 |
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 2 | 11.8275 | 12.8371 | 169.1 | 84 | torch_allocator |  |  | cudnn_benchmark=off; compile_time_s=16.43 |
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 4 | 10.7712 | 12.8267 | 371.4 | 105 | torch_allocator |  |  | cudnn_benchmark=off; compile_time_s=15.79 |
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 8 | 10.0520 | 11.3109 | 795.9 | 147 | torch_allocator |  |  | cudnn_benchmark=off; compile_time_s=16.68 |
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 16 | 8.9051 | 11.2437 | 1796.7 | 156 | torch_allocator |  |  | cudnn_benchmark=off; compile_time_s=17.32 |
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 32 | 8.4388 | 9.3532 | 3792.0 | 248 | torch_allocator |  |  | cudnn_benchmark=off; compile_time_s=17.19 |
| compile_ce_fp32_sweep | compile (cuda/inductor:default) | fp32 | 64 | 13.0527 | 13.6751 | 4903.2 | 465 | torch_allocator | 2.05x | 13.18x | cudnn_benchmark=off; compile_time_s=17.30 |
| cpu_student_fp32 | eager | fp32 | 1 | 17.8534 | 25.9725 | 56.0 | n/a | not_measured_cpu |  |  |  |
| cpu_teacher_fp32 | eager | fp32 | 1 | 83.5139 | 93.9172 | 12.0 | n/a | not_measured_cpu |  |  |  |
| mem_ce_bf16_cudnnoff_nvml_process | eager | bf16 | 1 | 8.7733 | 11.4274 | 114.0 | 62 | nvml_process | 6.42x | 0.59x | cudnn_benchmark=off |
| mem_ce_bf16_cudnnoff_nvml_process | eager | bf16 | 64 | 10.5612 | 13.7079 | 6059.9 | 566 | nvml_process | 2.14x | 16.28x | cudnn_benchmark=off |
| mem_ce_bf16_cudnnoff_torch_allocator | eager | bf16 | 1 | 8.8991 | 10.7825 | 112.4 | 33 | torch_allocator | 10.46x | 0.58x | cudnn_benchmark=off |
| mem_ce_bf16_cudnnoff_torch_allocator | eager | bf16 | 64 | 10.5117 | 10.9521 | 6088.5 | 432 | torch_allocator | 2.20x | 16.37x | cudnn_benchmark=off |
| mem_ce_bf16_cudnnon_nvml_process | eager | bf16 | 1 | 8.4061 | 12.7098 | 119.0 | 62 | nvml_process | 6.42x | 0.61x | cudnn_benchmark=on |
| mem_ce_bf16_cudnnon_nvml_process | eager | bf16 | 64 | 10.4444 | 12.5391 | 6127.7 | 564 | nvml_process | 2.15x | 16.46x | cudnn_benchmark=on |
| mem_ce_bf16_cudnnon_torch_allocator | eager | bf16 | 1 | 8.6084 | 10.5824 | 116.2 | 33 | torch_allocator | 10.40x | 0.59x | cudnn_benchmark=on |
| mem_ce_bf16_cudnnon_torch_allocator | eager | bf16 | 64 | 10.4809 | 10.8637 | 6106.3 | 848 | torch_allocator | 1.12x | 16.42x | cudnn_benchmark=on |
| mem_ce_fp32_cudnnoff_nvml_process | eager | fp32 | 1 | 6.4799 | 8.2566 | 154.3 | 66 | nvml_process | 6.03x | 0.79x | cudnn_benchmark=off |
| mem_ce_fp32_cudnnoff_nvml_process | eager | fp32 | 64 | 14.6031 | 14.9695 | 4382.6 | 986 | nvml_process | 1.23x | 11.78x | cudnn_benchmark=off |
| mem_ce_fp32_cudnnoff_torch_allocator | eager | fp32 | 1 | 6.5410 | 8.2456 | 152.9 | 36 | torch_allocator | 9.66x | 0.78x | cudnn_benchmark=off |
| mem_ce_fp32_cudnnoff_torch_allocator | eager | fp32 | 64 | 14.6078 | 14.9674 | 4381.2 | 795 | torch_allocator | 1.19x | 11.78x | cudnn_benchmark=off |
| mem_ce_fp32_cudnnon_nvml_process | eager | fp32 | 1 | 6.2449 | 9.0445 | 160.1 | 66 | nvml_process | 6.03x | 0.82x | cudnn_benchmark=on |
| mem_ce_fp32_cudnnon_nvml_process | eager | fp32 | 64 | 14.4866 | 14.7795 | 4417.9 | 966 | nvml_process | 1.26x | 11.87x | cudnn_benchmark=on |
| mem_ce_fp32_cudnnon_torch_allocator | eager | fp32 | 1 | 6.2720 | 7.7479 | 159.4 | 919 | torch_allocator | 0.38x | 0.82x | cudnn_benchmark=on |
| mem_ce_fp32_cudnnon_torch_allocator | eager | fp32 | 64 | 14.5018 | 14.8417 | 4413.2 | 1281 | torch_allocator | 0.74x | 11.87x | cudnn_benchmark=on |
| mem_teacher_bf16_nvml_process | eager | bf16 | 1 | 5.5178 | 6.4512 | 181.2 | 568 | nvml_process | 0.70x | 0.93x |  |
| mem_teacher_bf16_nvml_process | eager | bf16 | 64 | 25.7599 | 26.3678 | 2484.5 | 1102 | nvml_process | 1.10x | 6.68x |  |
| mem_teacher_bf16_torch_allocator | eager | bf16 | 1 | 5.7940 | 7.2856 | 172.6 | 518 | torch_allocator | 0.67x | 0.88x |  |
| mem_teacher_bf16_torch_allocator | eager | bf16 | 64 | 25.8136 | 26.1928 | 2479.3 | 925 | torch_allocator | 1.03x | 6.67x |  |
| mem_teacher_fp32_nvml_process | eager | fp32 | 1 | 5.1348 | 5.7429 | 194.7 | 398 | nvml_process | 1.00x | 1.00x |  |
| mem_teacher_fp32_nvml_process | eager | fp32 | 64 | 171.9588 | 172.3304 | 372.2 | 1214 | nvml_process | 1.00x | 1.00x |  |
| mem_teacher_fp32_torch_allocator | eager | fp32 | 1 | 5.1213 | 6.2950 | 195.3 | 345 | torch_allocator | 1.00x | 1.00x |  |
| mem_teacher_fp32_torch_allocator | eager | fp32 | 64 | 172.0690 | 172.7055 | 371.9 | 950 | torch_allocator | 1.00x | 1.00x |  |
| ort_cpu_ce_fp32 | ort (CPUExecutionProvider) | fp32 | 1 | 6.4709 | 7.0445 | 154.5 | n/a | not_measured_cpu |  |  | intra_op_threads=4 |
| ort_cpu_ce_fp32 | ort (CPUExecutionProvider) | fp32 | 8 | 36.1829 | 54.6063 | 221.1 | n/a | not_measured_cpu |  |  | intra_op_threads=4 |
| ort_cpu_ce_fp32 | ort (CPUExecutionProvider) | fp32 | 32 | 134.8289 | 174.4427 | 237.3 | n/a | not_measured_cpu |  |  | intra_op_threads=4 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 1 | 2.6534 | 5.6794 | 376.9 | 52 | nvml_process | 7.65x | 1.94x | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 2 | 3.6338 | 4.0048 | 550.4 | 106 | nvml_process |  |  | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 4 | 3.4476 | 3.5688 | 1160.2 | 106 | nvml_process |  |  | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 8 | 4.1257 | 4.3560 | 1939.1 | 170 | nvml_process |  |  | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 16 | 5.5242 | 5.6377 | 2896.3 | 298 | nvml_process |  |  | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 32 | 8.4082 | 8.7279 | 3805.8 | 478 | nvml_process |  |  | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32 | ort (CUDAExecutionProvider) | fp32 | 64 | 14.3736 | 14.8072 | 4452.6 | 900 | nvml_process | 1.35x | 11.96x | ort cuda use_tf32=0 |
| ort_cuda_ce_fp32_parity | ort (CUDAExecutionProvider) | fp32 | 8 | 5.0732 | 5.2306 | 1576.9 | 170 | nvml_process |  |  | ort cuda use_tf32=0 |
| trt10_fp32_b1 | trt (tensorrt-10.3.0) | fp32 | 1 | 1.3748 | 1.6287 | 727.4 | 50 | nvml_process | 7.96x | 3.74x | real-image parity vs eager: top-1 1.0 on 64 val images, max |logit diff| 4.96e-05 |
| trt10_fp32_b64 | trt (tensorrt-10.3.0) | fp32 | 64 | 9.3336 | 9.7100 | 6856.9 | 688 | nvml_process | 1.76x | 18.42x | real-image parity vs eager: top-1 1.0 on 64 val images, max |logit diff| 4.39e-05 |
| trt_fp32_b1 | trt (tensorrt-11.5.0.63) | fp32 | 1 | 1.3934 | 1.5830 | 717.6 | 98 | nvml_process | 4.06x | 3.69x | real-image parity vs eager: top-1 1.0 on 64 val images, max |logit diff| 4.01e-05 |
| trt_fp32_b64 | trt (tensorrt-11.5.0.63) | fp32 | 64 | 9.1435 | 10.1747 | 6999.5 | 704 | nvml_process | 1.72x | 18.81x | real-image parity vs eager: top-1 1.0 on 64 val images, max |logit diff| 4.58e-05 |
