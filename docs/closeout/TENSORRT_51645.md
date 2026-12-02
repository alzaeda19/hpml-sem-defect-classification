# TensorRT A100 diagnostic, Burst job 51645

The two engines used the same trained QAT weights from job 43321. In this single paired run, Q/DQ raised median batch-one GPU compute time by 12.44% and lowered batch-64 median time by 1.58%. TensorRT reported approximately 59% less activation memory at both batch sizes. The 1.61% batch-64 throughput gain is a single-run observation. The compiled FP32 CE student remains the candidate evaluated in the frozen held-out protocol.

## Timing and memory

| Batch | Engine | GPU p50 (ms/batch) | GPU p99 (ms/batch) | Images/s | Activation memory (MiB) | TRT-managed GPU memory after context creation (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | FP32 | 1.04639 | 1.04980 | 951.464 | 9.59 | 24 |
| 1 | Q/DQ | 1.17651 | 1.17969 | 846.749 | 3.92 | 8 |
| 64 | FP32 | 9.78638 | 9.80383 | 6,536.128 | 611.75 | 627 |
| 64 | Q/DQ | 9.63184 | 9.64624 | 6,641.344 | 250.36 | 255 |

TensorRT 10.3.0 ran on one NVIDIA A100-SXM4-40GB with driver 610.43.02. Both builds used fixed shapes, strong typing, and disabled TF32. Each timed run used random inputs, 1,000 ms warmup, at least 5 seconds of timing, and disabled host/device transfers. GPU time excludes engine building, image preprocessing, and I/O. Throughput is the reported batches/s multiplied by batch size. Raw timing files contain 4,760, 4,236, 512, and 520 samples respectively and reproduce the reported p50 and p99. These iterations share the same run.

Activation memory comes from the builder's byte counts. The final memory column uses the rounded GPU total reported by TensorRT at execution-context creation. Incremental context allocations were 9, 4, 612, and 251 MiB respectively. Whole-process and whole-device peak memory were outside the measurement scope.

## Timed layer placement

Engine inspector layers were joined by exact name to the separate timed layer profiles. All 260 batch-one and 242 batch-64 Q/DQ engine-layer entries matched profile entries. All 81 convolutions at each batch used INT8 input and weight formats and integer convolution tactics. The classifier GEMM used two INT8 matrix operands and an integer GEMM tactic with a floating output. Of the 81 convolutions, 47 emitted FP32 and 34 emitted INT8. All 17 pooling layers had FP32 inputs and outputs. Generated compute kernels also used floating tensors.

| Q/DQ batch | Convolutions, share of profile time | Classifier GEMM | Reformat layer count | Reformat share | Pooling share |
|---:|---:|---:|---:|---:|---:|
| 1 | 44.07% | 0.58% | 67 | 27.09% | 11.90% |
| 64 | 59.53% | 0.12% | 75 | 16.70% | 6.68% |

There were 47 FP32-to-INT8 reformats at each batch. The other reformats changed INT8 tensor layouts. The separate profile measures time spent in layer groups, including fused work. It cannot partition individual instructions or establish how much faster a run would be if a particular conversion were removed.

## Export history and quality

TensorRT job 48994 first reported an unsupported format at the head weight quantizer. Job 50573 used a static scale for that head and first reported the same error at a block convolution. The successful graph stores all 82 verified per-channel weight scales as initializers. On the full validation split, its CPU ONNX logits exactly matched the original Q/DQ graph on 688 images. The original CPU Q/DQ export matched PyTorch QAT on 686/688 top-1 predictions and failed strict logit parity (maximum absolute difference 8.130293, tolerance 0.001). The same-weights FP32 ONNX comparator passed the 64-image real validation check and dynamic-batch check. Its two-image synthetic stress test exceeded the absolute tolerance.

Job 51645 timed inference on random inputs. It establishes GPU placement and performance. [Job 53287](VALIDATION_53287.md) subsequently tested these saved engines on 688 validation images. FP32 passed strict parity. Q/DQ matched 687/688 trained QAT predictions at both batch sizes and exceeded the logit tolerance. There is no INT8 held-out result. The frozen test is closed.

## Evidence

[Verified job archive](evidence/sem-trt-51645-evidence.tar.gz) · SHA-256 `9788e76225f95c513c2657f6fda58d26642932058d7eeb7176f8376b97f8cad0`

The archive includes the four build and benchmark logs, raw timing arrays, inspector and profile exports, engine and input hash manifests, device record, launcher, and parity receipts. The measured Q/DQ file has SHA-256 `9b6dcf6db836968e5a99cd059991e42efd73278ac295d6c2a1f1ee88119b3d8d`. The matching FP32 file has SHA-256 `05a0029950868a80d21c819ec33fbd420c2b3d7e6aff69272c25662db3c99845`. Serialized plans were intentionally excluded from the downloaded archive.
