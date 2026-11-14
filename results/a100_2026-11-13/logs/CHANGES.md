## 2026-11-13: diagnostic teacher run without class weights
- What: extra run teacher_dinov2_224_unweighted with --set train.class_balanced=false; everything else as in configs/teacher_dinov2.yaml. The original run teacher_dinov2_224 is kept unchanged.
- Why: the default run (inverse-frequency class weights) collapsed: val accuracy 0.01 to 0.03 over 15 epochs, flat train loss about 10.5, c5 F1 0.0029 (the value for predicting c5 on every val image). Weights from train counts make one c5 image weigh about 1,400 times one c3 image (c3 is 87% of the data).
- Diagnostic only, not a final config choice.
