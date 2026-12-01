# Final presentation draft

Al-Zayed Al-Hassan and Sharvin Gavad · HPML ECE-GY 9143

This is a five-minute rehearsal draft, not a confirmed course time limit. The seven sections can also serve as slide headings.

1. **0:00–0:35 · What should run on the inspection line?** A lightweight model needs to work both for one image now and for a queue of images. We compared a DINOv2 teacher with EfficientNet students trained with cross-entropy (CE) and knowledge distillation (KD). Batch-1 latency and batch-64 throughput called for different optimizations.
2. **0:35–1:15 · Small model, different tradeoffs.** On an A100, the eager FP32 CE student processed 4,138 images/s at batch 64 versus 363 for the teacher (11.39×). That did not translate to faster eager batch-1 inference or lower tracked peak allocator memory. These are matched model-forward timings, not end-to-end factory timings. Job 43136.
3. **1:15–2:10 · Compilation improved batch-1 latency.** For the same CE checkpoint, the median across three paired run medians fell from 9.095 to 3.842 ms (2.37×). The p99 fell from 9.936 to 4.163 ms (2.39×, comparing the medians of each run’s p99). These are warm measurements; a one-time compile of roughly 40–58 seconds is excluded. Jobs 43186, 43201 and 43209.
4. **2:10–3:05 · Frozen held-out test confirmed the candidate.** On 688 images, compiled FP32 CE reached 99.709% accuracy and 0.993770 four-class macro-F1, 0.294 percentage points below the teacher and within the predeclared 1-point limit. All 688 compiled/eager labels matched; the largest logit difference was 0.000122, below 0.001. One held-out example each for c2 and c5 limits conclusions about rare defects. Job 43337.
5. **3:05–3:55 · Training recovered some quantized accuracy; export still failed.** On validation, symmetric weight-and-activation PTQ collapsed to six-class macro-F1 0.020; weights-only simulation retained 0.982. Trained W8A8 QAT recovered four-class F1 to 0.97347 versus 0.97368 for its FP32 training control, but six-class F1 was 0.81565 versus 0.98245. The CPU ONNX export matched 686/688 labels and missed its logit tolerance. Signed Q/DQ graph nodes are not evidence of GPU INT8 compute. Jobs 43287 and 43321.
6. **3:55–4:35 · TensorRT verified INT8 compute.** On one A100, 81 convolutions and the classifier used INT8 in both Q/DQ engines. FP32 and Q/DQ shared the same QAT weights. Q/DQ increased batch-one median GPU time from 1.046 to 1.177 ms and raised batch-64 throughput from 6,536 to 6,641 images/s in one run. Activation memory fell about 59%. Reformatting consumed 27% of profiled time at batch one. Job 51645.
7. **4:35–5:00 · Recommendation.** Compiled FP32 CE remains the batch-one candidate that passed the frozen quality gate. BF16 is a batched option with a logit-parity caveat. The TensorRT timings establish performance on random inputs. Real-image GPU parity and a FlashAttention speedup remain unverified. Keep future quality checks on validation.

## Submission preflight

- Reconcile the repository README and final slide deck against the same evidence. Keep proposed methods distinct from measured outcomes.
- Check the signed-in assignment for repository access instructions, permitted attachments and talk length. Do not change repo visibility or grant access before checking the course route.
- Distinguish the measured source revision (`7b8a6aa406ed56c7f135c949b35459073794f64e`) from the exact final submission commit. Use a commit permalink for the latter and verify links and archive checksums.
