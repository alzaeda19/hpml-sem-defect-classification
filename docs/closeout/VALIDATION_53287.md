# Real-image GPU validation and teacher FlashAttention

Burst job 53287 completed both evaluations on an NVIDIA A100-SXM4-40GB. The dataset was the 688-image Carinthia validation split at 224 × 224. The four TensorRT engines came from job 51645. The trained student weights came from job 43321 and the DINOv2 ViT-B/14 teacher checkpoint came from job 41659.

## Student predictions

| Runtime and configuration | Correct / 688 | Accuracy | Four-class macro-F1 | Six-class macro-F1 |
|---|---:|---:|---:|---:|
| PyTorch, ONNX Runtime and TensorRT FP32, QAT weights with fake quantization off | 594 | 86.3372% | 0.317199 | 0.211466 |
| PyTorch QAT, fake quantization on | 683 | 99.2733% | 0.973472 | 0.815648 |
| ONNX Runtime CPU, static-scale Q/DQ graph | 683 | 99.2733% | 0.957504 | 0.749447 |
| TensorRT GPU, static-scale Q/DQ engine at B1 and B64 | 682 | 99.1279% | 0.954425 | 0.747394 |

Strict parity requires all 688 top-1 predictions to agree and a maximum absolute logit difference of at most 0.001. The FP32 engine passed against both same-weight references at both batch sizes. Its largest difference across those four comparisons was 0.000075. The FP32 comparator tests the export of the QAT-trained weights with fake quantization disabled. The independently trained CE student remains the project's deployment candidate.

The Q/DQ engine matched its ONNX reference on 687/688 and the original PyTorch QAT model on 687/688 at each batch size. The maximum absolute difference was 17.2076 for each reference. PyTorch QAT and ONNX disagreed on two images. At validation offset 161 (true class 3), PyTorch and TensorRT predicted class 4 and ONNX predicted class 3. At offset 355 (true class 1), PyTorch predicted class 1 and ONNX and TensorRT predicted class 2. Class IDs here are one-based and offsets are zero-based. B1 and B64 TensorRT Q/DQ labels matched for all 688, with maximum absolute logit difference 2.23961. The Q/DQ engine remains diagnostic.

## Teacher attention

A profiler trace of a real validation image showed 12 FlashAttention operators and a named flash CUDA kernel under default BF16 autocast. Default FP32 used efficient attention in all 12 blocks. Forced BF16 math and forced BF16 flash both scored 683/688, with four-class macro-F1 0.970875 and six-class macro-F1 0.813917. Predictions agreed for all 688 images. The maximum absolute logit difference of 0.03125 exceeded the strict 0.001 threshold.

At batch one, median full-teacher latency was 14.141 ms for forced BF16 math attention and 9.596 ms for forced BF16 FlashAttention. This is a 1.474× speedup (32.1% lower latency) against forced math. Default BF16 already dispatched FlashAttention on the profiled image. Values are medians of four round medians from one A100 allocation. Each round used 20 warmups and 100 CUDA-event measurements on the same GPU-resident image. Timing excludes host transfers.

## Evidence

[Job 53287 evidence archive](evidence/sem-real-val-53287.tar.gz). SHA-256 `3646441df78a28d262a5df4b70c2da4911a55fd51a63f6f2a40e61e1a8f7232f`. The archive contains the engine and reference logits, validation labels, per-class reports, profiler summaries, round timings, launcher and engine hashes. All 14 reported pairs of student top-1 agreement counts and maximum absolute logit differences were reproduced from the saved arrays.
