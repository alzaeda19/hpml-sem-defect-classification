# Final presentation draft

Al-Zayed Al-Hassan and Sharvin Gavad · HPML ECE-GY 9143

This is a five-minute rehearsal draft, not a confirmed course time limit. The eight sections can also serve as slide headings.

1. **0:00–0:35 · What should run on the inspection line?** A lightweight model needs to work both for one image now and for a queue of images. We compared a DINOv2 teacher with EfficientNet students trained with cross-entropy (CE) and knowledge distillation (KD). Batch-1 latency and batch-64 throughput called for different optimizations.
2. **0:35–1:15 · Small model, different tradeoffs.** On an A100, the eager FP32 CE student processed 4,138 images/s at batch 64 versus 363 for the teacher (11.39×). That did not translate to faster eager batch-1 inference or lower tracked peak allocator memory. These are matched model-forward timings, not end-to-end factory timings. Job 43136.
3. **1:15–2:10 · Compilation improved batch-1 latency.** For the same CE checkpoint, the median across three paired run medians fell from 9.095 to 3.842 ms (2.37×). The p99 fell from 9.936 to 4.163 ms (2.39×, comparing the medians of each run’s p99). These are warm measurements; a one-time compile of roughly 40–58 seconds is excluded. Jobs 43186, 43201 and 43209.
4. **2:10–3:05 · Frozen held-out test confirmed the candidate.** On 688 images, compiled FP32 CE reached 99.709% accuracy and 0.993770 four-class macro-F1, 0.294 percentage points below the teacher and within the predeclared 1-point limit. All 688 compiled/eager labels matched; the largest logit difference was 0.000122, below 0.001. One held-out example each for c2 and c5 limits conclusions about rare defects. Job 43337.
5. **3:05–3:30 · Why quantization needed a trained model.** We isolated the activation quantizers as the source of the post-training collapse. Training with fake quantization restored four-class validation F1 to 0.97347. The six-class score fell to 0.81565 versus 0.98245 for the matched training control. Two validation classes had one example each. Job 43321.
6. **3:30–4:00 · What INT8 bought.** The TensorRT inspector and timings confirmed INT8 execution in 81 convolutions and the classifier. At batch 64 the engine needed 250 MiB of activation memory versus 612 MiB for FP32, with 1.6% higher throughput. At batch one quantization increased median GPU compute time by 12.4%. Reformatting took 27% of profiled time there. Job 51645.
7. **4:00–4:35 · Where FlashAttention helped.** In the teacher, switching from forced BF16 math attention to forced flash cut median batch-one inference time from 14.14 to 9.60 ms. A profiler trace showed that default BF16 already used flash in all 12 blocks. The forced modes agreed on all 688 validation labels, even though the maximum logit difference was 0.03125. We measured 224-pixel inference at batch one. Job 53287.
8. **4:35–5:00 · Which model would we use?** Compiled FP32 CE met the frozen quality target. On validation, the separate same-QAT-weight FP32 TensorRT engine also passed its parity check. The quantized engine changed one class 1 prediction to class 2 versus trained QAT. That matters for rare defects and keeps INT8 diagnostic. The next field measurement is end-to-end inspection latency.

**Suggested speaker handoff.** Al covers slides 1–4 and ends with the held-out result. Sharvin takes slides 5–8, starting with the question “Could INT8 improve on that result?” Swap parts if preferred. If asked about the 1.47× speedup, name the forced BF16 math baseline. If asked about 4× memory savings, explain the difference between TensorRT activation memory and whole-device peak memory.

## Submission preflight

- Reconcile the repository README and final slide deck against the same evidence. Keep proposed methods distinct from measured outcomes.
- Check the signed-in assignment for repository access instructions, permitted attachments and talk length. Do not change repo visibility or grant access before checking the course route.
- Distinguish the measured source revision (`7b8a6aa406ed56c7f135c949b35459073794f64e`) from the exact final submission commit. Use a commit permalink for the latter and verify links and archive checksums.
