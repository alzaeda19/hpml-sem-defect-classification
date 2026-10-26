# Workstream 3: Knowledge distillation

Owner suggestion: Zayed, Nov 3 to Nov 16.

## Existing status (2026-10-26)

Code is written and unit-tested on CPU with random tensors; no real run has happened yet because
the dataset (WS1) and the teacher checkpoint (WS2) do not exist yet.

- `src/semdefect/distill/student.py`: `build_student(name, num_classes=6, pretrained=True, img_size=224)`
  for `efficientnet_b0`, `mobilevit_s`, `mobilenetv3_small_100`, `resnet18` (any other timm classifier
  name also works). Validates the name with `timm.list_models` and raises a clear `ValueError`.
  Records `num_params`; `estimate_macs` uses fvcore, then thop, and returns `None` if neither is
  installed (neither is installed on the dev box, so MAC counts must be produced on the cluster
  after `pip install fvcore`).
- `src/semdefect/distill/losses.py`: `kd_loss` = `alpha * T^2 * KL(softmax(t/T) || softmax(s/T))
  + (1 - alpha) * CE(s, y, weight=class_weights)` with `log_softmax` and
  `F.kl_div(reduction="batchmean", log_target=True)`. Optional OFA-lite term: `OFALiteHead` projects the
  pooled `forward_features` output of the student to logits and adds `beta * T^2 * KL` against the
  teacher. This is a cheap single-branch approximation of One-for-All (Hao et al., NeurIPS 2023),
  not the paper's multi-exit, target-enhanced method; `beta` defaults to 0 (off).
- `src/semdefect/distill/train.py`: `distill(cfg, teacher, student, train_ds, val_ds)` with the teacher
  frozen in eval mode, AdamW + warmup + cosine, bf16 autocast on CUDA, `balanced` class weights option,
  optional `cache_teacher_logits` (one pass over the train set, no augmentation), per-epoch val macro-F1
  and per-class F1 via `semdefect.common.metrics`, `best.pt` + `metrics.json` + `config.yaml` under
  `results/<run_name>/`, and `teacher_macro_f1` + `macro_f1_drop_points` in `metrics.json`.
  `run_sweep` runs every (T, alpha) pair sequentially and rewrites `sweep_summary.csv` after each run so a
  partial sweep is still usable. CLI: `--config`, `--teacher-ckpt`, `--split-file`, `--set k=v`,
  `--sweep --temperatures 2,4,8 --alphas 0.5,0.7,0.9`.
- Configs: `configs/distill_effb0.yaml`, `configs/distill_mobilevit.yaml` (224 px, batch 64, 30 epochs,
  seed 42, sweep T in {2, 4, 8}, alpha in {0.5, 0.7, 0.9}), `configs/distill_smoke.yaml` (resnet18 teacher
  and student, 32 px, 1 epoch).
- Slurm: `scripts/slurm/distill_sweep.sbatch` (A100, 6 h, 32 GB, 8 CPUs). Not submitted.

## Dependencies

- WS2: a teacher checkpoint at `results/teacher_dinov2/best.pt` and `semdefect.teacher.build_teacher`.
  `train.py` loads a raw state dict or a dict holding one under `model_state_dict`, `state_dict`,
  `model`, or `teacher_state_dict` (strict=False, logs mismatches). If WS2 uses another key, add it to
  `_build_teacher_from_cfg`.
- WS1: `semdefect.data.CarinthiaDataset` and a split JSON from `make_splits`. The train transform in
  `train.py` is a tensor `Resize` + random flips; if WS1 ships its own transforms, swap them in.
- The teacher at 224 px (ViT-B/14) costs about 9 forward passes per student step in the no-cache mode;
  one A100 handles the 9-run sweep in well under 6 h at 4.6k images, so no cache is needed for Carinthia.

## Outputs

- `results/distill_effb0/T{T}_a{alpha}/{best.pt, metrics.json, config.yaml}` for each pair.
- `results/distill_effb0/sweep_summary.csv` with columns run_name, temperature, alpha, beta, macro_f1,
  accuracy, teacher_macro_f1, macro_f1_drop_points, best_epoch, student_params, student_macs, train_time_s.
- Same for `distill_mobilevit`.
- `best.pt` holds `student_state_dict`, `student_name`, `img_size`, `num_classes` so WS4 (quant/export)
  and WS5 (bench) can rebuild the student with `build_student(student_name, pretrained=False)` and load it.

## Acceptance tests

`python3 -m pytest tests/test_distill_*.py -q` (21 tests, about 18 s on 2 CPU cores):

- `test_distill_student.py`: each student name builds with `pretrained=False` and maps `[2,3,64,64]` to
  `[2,6]`; unknown names raise; MAC estimate is a number or `None`.
- `test_distill_losses.py`: `kd_loss` equals CE at alpha=0 (with and without class weights), equals
  `T^2 * KL` at alpha=1 for T in {1,2,4,8}, is a convex combination in between, KL is zero when student
  equals teacher, gradients reach the student only, OFA-lite term adds `beta * T^2 * KL`.
- `test_distill_train.py`: one epoch resnet18 to resnet18 at 32 px on 24 samples writes `metrics.json`
  with `macro_f1`, `teacher_macro_f1`, `macro_f1_drop_points`; cached-logit + OFA-lite path runs; a sweep
  of two configs writes `sweep_summary.csv` with two rows; config loading and `--set` overrides work.

## Midpoint deliverable (Nov 13)

1. At least one distilled EfficientNet-B0 at 224 px with val macro-F1 and per-class F1 next to the
   teacher's (from `metrics.json`: `macro_f1`, `per_class`, `teacher_macro_f1`, `teacher_per_class`,
   `macro_f1_drop_points`).
2. The T x alpha sweep table from `sweep_summary.csv`, even if partial (the file is rewritten after every
   run).
3. Param and MAC counts for EfficientNet-B0 and MobileViT-S vs. the teacher (`student_params`,
   `teacher_params`, `student_macs`; install fvcore on the cluster for MACs).
4. A sentence on whether class-balanced CE (`class_weights: balanced`) or plain CE was used.

## Risks

- Classes 2 and 5 (8 and 4 images) dominate macro-F1 noise: one held-out example flips per-class F1
  between 0 and 1, which moves six-class macro-F1 by up to 16 points. Report both the six-class and the
  four-class macro-F1 (per DATASET_NOTES option a) and select the best epoch on the four-class number if
  the team adopts it; `metrics.json` keeps the full confusion matrix so the four-class figure can be
  recomputed offline.
- The teacher is needed at train time on every batch unless logits are cached. Cache only with
  deterministic transforms (`cache_teacher_logits: true` forces the val transform onto the train set in
  `train.py`), because augmentation changes the inputs and stale logits would teach the wrong target.
- Small val set: the sweep differences between neighbouring (T, alpha) pairs will be within noise; pick by
  macro-F1 then by lowest drop, and say so in the report rather than claiming a winner.
- MobileViT-S needs inputs divisible by 32 (fine at 224) and is slower per MAC than EfficientNet-B0 on
  CPU; if the WS5 benchmark shows it misses the 10x target, drop it from the sweep and keep the budget
  for EfficientNet-B0 seeds.
- `pretrained=True` students need the timm weights downloaded once on a login node; the compute nodes
  may have no network. Pre-download with `timm.create_model(name, pretrained=True)` before `sbatch`.
