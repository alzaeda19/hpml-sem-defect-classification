# Verified follow-on experiments

## Trained QAT and matched FP32 control (43321)

Each arm completed 300 A100 training steps with VAL-only selection. The QAT arm used symmetric W8A8 fake quantization initialized from the same 512 TRAIN calibration images. Its best step was 200; the FP32 control's was 150. Job exit 3 was assigned to failed export validation after both training artifacts were written.

| Model | Accuracy | Macro-F1 (4) | Macro-F1 (6) |
|---|---:|---:|---:|
| Original CE FP32 | 0.994186 | 0.973679 | 0.982453 |
| Symmetric fake-quant step 0 | 0.062500 | 0.029412 | 0.019608 |
| Trained symmetric W8A8 QAT, step 200 | 0.992733 | 0.973472 | 0.815648 |
| Matched FP32 control, step 150 | 0.994186 | 0.973679 | 0.982453 |
| Trained QAT Q/DQ graph, CPU ONNX Runtime | 0.992733 | 0.957504 | 0.749447 |

Trained QAT recovered four-class quality versus step zero, but it missed the sole c5 validation example and lost about 16.68 points of six-class macro-F1 versus the control. The Q/DQ export passed signed-zero structure (328 nodes) but failed its own parity gate (686/688 agreement; max absolute difference 8.130293 vs 0.001). These are trained QAT and export-diagnostic results, not a deployable INT8 candidate.

Job 51645 subsequently confirmed mixed-precision GPU execution using the same trained weights. Storing all 82 weight scales as constants preserved these Q/DQ CPU validation outputs exactly. The PyTorch parity failure above still applies. [TensorRT diagnostic and raw evidence](TENSORRT_51645.md)

## Frozen one-shot holdout (43337)

Al-Zayed Al-Hassan approved the frozen compiled CE FP32 batch-1 candidate and scope before the holdout. The approved manifest, opening receipt, and summary share the exact SHA-256. No thresholds or models were changed after the test opening. Timings were not remeasured.

| Model | Accuracy | Macro-F1 (4) | Macro-F1 (6) |
|---|---:|---:|---:|
| DINOv2 teacher, eager FP32 (B1) | 0.997093 | 0.996710 | 0.831140 |
| CE eager FP32 (B1) | 0.997093 | 0.993770 | 0.995847 |
| CE compiled FP32 (B1, frozen candidate) | 0.997093 | 0.993770 | 0.995847 |
| CE eager FP32 (B64) | 0.997093 | 0.993770 | 0.995847 |
| CE BF16 contiguous (B64) | 0.997093 | 0.993770 | 0.995847 |
| KD eager FP32 (B1) | 0.997093 | 0.996710 | 0.831140 |

The candidate's primary four-class F1 drop from the teacher was 0.294039 percentage points, within the predeclared 1-point limit. Compiled versus eager CE batch 1: 688/688 labels matched, maximum absolute logit difference 0.00012207, within 0.001. Class supports were 8/1/601/43/1/34. The six-class advantage is sensitive to one c5 example, which the CE candidate got right and the teacher missed. INT8 was excluded before freeze and has no held-out score.

- [43321 archive](evidence/sem-qat-43321-evidence.tar.gz), SHA-256 `da109fd654827b3d5879227ad18b0bfe0a7fcfa13a12948b2b2d705ff4730030`.
- [43337 archive](evidence/sem-holdout-43337-evidence.tar.gz), SHA-256 `eff35f7d9bd8f27e7ec7d27730a591a2916c37f78686b0a6d8e323cbba24209f`.
