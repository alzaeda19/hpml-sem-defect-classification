# HPML final oral rehearsal

The course allows up to 5 minutes per person, followed by about 3–5 minutes of Q&A per person. Aim for about 4:15 each, including the handoff. Confirm this suggested split and individual contributions together. No recorded demo.

## Al: slides 1–7, about 4:20

| Slides | Time | What to say |
|---|---:|---|
| 1–2 | 1:00 | Inline inspection has two workloads: one image now or many images waiting. Student size did not predict batch-one latency. The rare classes have one test example each; the crop addresses a known shortcut, not every source of leakage. |
| 3–4 | 1:05 | Explain CE versus KD, why validation chose the candidate before test, and why we held the checkpoint and precision fixed to isolate compilation. Use one sentence on warm forward timing and memory scope. |
| 5–6 | 1:15 | Lead with 9.095 to 3.842 ms warm batch-one p50 and name the same CE eager baseline. At batch 64 the 11.39× comparison is eager student versus teacher, a different benchmark. One-time compile and I/O are excluded. |
| 7 | 1:00 | Explain 99.709% accuracy and the 0.294 percentage-point four-class macro-F1 gap. Compiled and eager agreed on all 688 images. Handoff: “Sharvin will show whether quantization and attention offered any additional wins.” |

## Sharvin: slides 8–11, about 4:05

| Slides | Time | What to say |
|---|---:|---|
| 8 | 1:50 | Explain one practical detail of the matched HPC workflow, then why activation PTQ collapsed and why QAT recovery depends on the metric. The paired TensorRT measurements show 59% less activation memory at batch 64 but slower batch-one inference. Separate random-input timing from real-image validation: Q/DQ matched 687 of 688 trained QAT predictions and missed strict parity. |
| 9 | 1:05 | Compare forced BF16 math and forced BF16 flash on the same teacher. Default BF16 already used flash. The two forced modes agreed on labels, but their logit difference exceeded the strict tolerance. |
| 10–11 | 1:10 | Recommend compiled FP32 CE for warm batch one; explain why INT8 remains diagnostic. For field deployment, measure decoding, queueing and transfers, and collect more examples with wafer IDs. Point to the repo and README. |

## Likely Q&A

- **What if a worker handles only 2,000 images before restart?** At about 5.25 ms saved per warm image, only about 10.5 seconds are recovered. With a fresh compile cost of roughly 40–58 seconds, the illustrative break-even is 7,600–11,000 serial batch-one images, assuming no reusable cache and similar steady-state timing.
- **Did INT8 improve speed?** One paired TensorRT run was 12.4% slower at batch one and 1.6% faster in throughput at batch 64. Activation memory declined; whole-device peak was not measured. The Q/DQ engine is not the held-out candidate.
- **Did FlashAttention speed up the default teacher?** No comparison established that. The 1.47× gain was relative to forced BF16 math; default BF16 already selected flash.
- **Does the held-out score establish field readiness?** No. Rare-class counts are too small, a wafer-level split was not independently verified, and the timing excludes preprocessing, transfers and queueing.
