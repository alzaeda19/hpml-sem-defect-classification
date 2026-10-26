# Workstream 2: Teacher baseline and profiling

Owner suggestion: Sharvin (Oct 20 to Nov 2). Reviewer: Zayed.

## Existing status

Nothing existed for this workstream before 2026-10-26. All targets in the proposal (teacher
macro-F1, FP32 eager throughput, 10x speedup reference point) are proposed, not achieved. The
code below has been exercised on CPU with random weights only; no real Carinthia image has been
seen by any model yet, and no GPU number exists.

What now exists (all CPU-tested, no network):

| File | Purpose |
| --- | --- |
| `src/semdefect/teacher/model.py` | `build_teacher(name, num_classes, pretrained, img_size, drop_path)`; alias table (`dinov2_vitb14` -> timm `vit_base_patch14_dinov2`, `tiny`, `resnet18`); `dynamic_img_size=True` for ViTs so 224 / 518 / 1022 px work on the same module; `param_groups()` for head vs backbone learning rates |
| `src/semdefect/teacher/train.py` | config-driven fine-tune: AdamW, cosine with warmup, label smoothing, optional inverse-frequency class weights, bf16 autocast on CUDA, gradient checkpointing flag, per-epoch train loss / val macro-F1 / per-class F1, best checkpoint by val macro-F1. `train_teacher(cfg, train_ds, val_ds, test_ds=None)` for tests; `python -m semdefect.teacher.train --config ... --set k=v` for Greene. `semdefect.data` is imported lazily inside `main()` |
| `src/semdefect/teacher/profile.py` | `profile_model(model, batch_size, img_size, device, steps, warmup)` -> latency p50/p99 ms, images/sec, peak memory, param count; top-15 CUDA kernel table via `torch.profiler` on CUDA; prints the `nsys profile --trace=cuda,nvtx,...` command (never runs it) |
| `configs/teacher_dinov2.yaml` | real run: DINOv2 ViT-B/14, 224 px, batch 32, 15 epochs, lr 1e-4 head / 1e-5 backbone, seed 42, `data/splits_seed42.json` |
| `configs/teacher_smoke.yaml` | resnet18, 64 px, 1 epoch, random init, CPU |
| `scripts/slurm/teacher_finetune.sbatch`, `teacher_profile.sbatch` | one A100, account `ece_gy_9143_b-2026fa`; module loads are placeholders; not submitted |
| `tests/test_teacher_{model,train,profile}.py` | 13 tests, about 25 s on 2 CPU cores |

## Dependencies

- Workstream 1: `semdefect.data.CarinthiaDataset` and `data/splits_seed42.json` from `make_splits`
  (contract in `docs/CONVENTIONS.md`). The teacher never splits inside the training script. The
  data module must also crop the right-edge border that leaks the label (see `docs/DATASET_NOTES.md`);
  the teacher does not do this itself.
- Greene GPU (A100) for every real number. CPU runs are smoke tests only.
- DINOv2 weights via timm / HF hub (`vit_base_patch14_dinov2.lvd142m`). Needs network once.
- Team decision on the macro-F1 definition for classes 2 and 5 (option a, b or c in
  `docs/DATASET_NOTES.md`). `metrics.json` always carries per-class F1, so any option can be
  recomputed from the saved confusion matrix without re-running.

## Outputs

- `results/teacher_dinov2_224/{best.pt, metrics.json, config.yaml, history.json}`:
  val and test macro-F1, accuracy, per-class precision / recall / F1 / support, confusion matrix,
  per-epoch history. `best.pt` is the checkpoint the distillation (WS3) and quantization (WS4)
  workstreams consume.
- `results/teacher_profile_dinov2_vitb14_{224,518}_fp32/{metrics.json, cuda_kernels_top15.txt}`:
  p50 / p99 latency, images/sec, peak memory, parameter count, top CUDA kernels.
- A printed `nsys` command line for a timeline capture, run by hand on Greene if wanted.

## Acceptance tests

- `python3 -m pytest tests/test_teacher_*.py -q` is green on CPU with no network.
- `build_teacher("resnet18"|"vit_tiny_patch16_224", pretrained=False)` maps `[2,3,64,64] -> [2,6]`.
- `build_teacher("dinov2_vitb14", pretrained=False)` resolves to `vit_base_patch14_dinov2` and
  forwards at a non-224 resolution; an unknown name raises a `ValueError` listing the timm matches.
- `train_teacher` for one epoch on a 24-sample random TensorDataset writes `metrics.json` with
  `macro_f1` and `per_class` keys, `config.yaml`, and `best.pt`.
- `profile_model` on CPU returns every key in `REQUIRED_KEYS`, with p99 >= p50 and images/sec > 0.
- On Greene (manual): the finetune job finishes within the 4 h limit and val macro-F1 on the real
  split beats a majority-class baseline by a wide margin; the profile job writes a kernel table.

## Midpoint deliverable (Nov 13)

1. Teacher fine-tuned at 224 px on the seed-42 split: val and test macro-F1 (six-class and the
   four-class variant agreed by the team) and per-class F1 table.
2. FP32 eager inference profile at 224 px, batch 32, on one A100: images/sec, p50 / p99 latency,
   peak memory, top-15 CUDA kernels by time. Same at 518 px if memory allows.
3. One roofline point for the teacher: FLOPs per image (from `fvcore` or timm's profile helper) over
   measured time, placed against the A100 FP32 / TF32 peak and HBM bandwidth. This is the reference
   the 10x student target is measured against.

## Risks

- DINOv2 weight download: Greene compute nodes may have no outbound network. Pre-download on a login
  node (`python -c "import timm; timm.create_model('vit_base_patch14_dinov2', pretrained=True)"`) with
  `HF_HOME` pointing at `$SCRATCH`, then run with `HF_HUB_OFFLINE=1` (the sbatch scripts set both).
- 1022 px memory: ViT-B/14 at 1022 px is about 5,329 tokens per image; attention memory grows
  quadratically. Batch 32 will not fit on a 40 GB A100 in FP32. Use batch 4 to 8, bf16, and
  gradient checkpointing for any training at that size; profiling at 1022 px is inference only.
- Native Carinthia resolution is still unknown. If images are small (about 128 px), upsampling to
  224 px makes the FP32 teacher cheap and the 10x gap must come from the student, not from tokens.
- Classes 2 and 5 (8 and 4 images) make six-class macro-F1 noisy; the checkpoint selection by val
  macro-F1 can flip on a single image. Consider selecting on the four-class macro-F1 once the team
  picks an option.
- `timm` versions: `dynamic_img_size` exists in timm >= 0.9. The factory retries without the ViT
  kwargs if a model rejects them, but a much older timm on Greene would silently lose the feature.
