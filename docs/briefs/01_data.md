# Workstream 1 brief: Data, provenance, leakage-safe splits

Date: 2026-10-26. Status: code complete on synthetic data; real data not yet downloaded.

## Existing status

Before this workstream, `src/semdefect/data/` was an empty directory. What existed and was
reused:

- `src/semdefect/common/synthetic.py`: `make_synthetic_carinthia` builds a 192-image stand-in
  (counts 40/8/30/30/4/80 for labels 1..6, grayscale JPEG, 3 px right border for defect classes
  and 2 px for class 6). All tests run on it through the `synthetic_root` / `synthetic_csv`
  fixtures in `tests/conftest.py`.
- `docs/DATASET_NOTES.md` scaffold facts: 4,591 rows, labels 1..6, class 2 has 8 images and
  class 5 has 4, class 6 is the "no defect" majority, JPEG grayscale with 32-hex file names,
  CSV columns `image_path,file_name,label`, no wafer/lot/tool metadata, and the right-edge
  border width (3 px vs 2 px) that leaks the label. Native image size and counts for classes
  1, 3, 4, 6 are still Unverified.
- `semdefect.NUM_CLASSES == 6`, `semdefect.CLASS_NAMES` (shared, frozen).

## Dependencies

- Upstream: none. The data module imports only `semdefect` (constants), numpy, PIL, torch,
  torchvision. Nothing from `common/` beyond the synthetic generator used in tests.
- Downstream: every other workstream. Teacher, distill, quant and bench consume
  `CarinthiaDataset` and `--split-file`; integration consumes the verify report and the
  committed split JSON for the midpoint report.

## Outputs (files)

| File | What it is |
| --- | --- |
| `src/semdefect/data/__init__.py` | exports `CarinthiaDataset`, `build_transforms`, `make_splits`, `load_split`, `IMAGENET_MEAN/STD` |
| `src/semdefect/data/dataset.py` | `CarinthiaDataset(csv_path, root, split_file=None, split="train", transform=None, channels=3, crop_right_px=4)`; label mapping 1..6 to 0..5 happens here only; crops the right 4 px; replicates gray to RGB; `class_counts()`; `CarinthiaDataset.default_transforms(image_size, channels)` and `build_transforms(image_size, train, channels)` with ImageNet normalization |
| `src/semdefect/data/splits.py` | `make_splits(csv_path, seed=42, val_frac=0.15, test_frac=0.15, min_stratify=20, out_json=None, near_duplicate_groups=None)`, `load_split(json_path)`, and a CLI (`python -m semdefect.data.splits --csv ... --out ... [--near-dup-report verify.json]`) |
| `scripts/verify_dataset.py` | CLI that measures row count, class counts, size distribution, modes, mean bytes per file, right-border width histogram by class, and dhash near-duplicate pairs/groups (Hamming <= 2) into a JSON report |
| `tests/test_data_dataset.py`, `tests/test_data_splits.py` | acceptance tests below |

Split JSON layout: `{"train": [...], "val": [...], "test": [...], "seed": 42, "policy": "...",
"counts": {split: {class_name: n}}, "val_frac", "test_frac", "min_stratify", "class_names",
"n_rows", "near_duplicate_groups", "source_csv"}`. File name lists are sorted.

Split policy as implemented: file names are sorted, then `numpy.random.default_rng(seed)`
permutes each class in fixed class order. Classes with >= 20 images are stratified at
70/15/15 (rounded, at least 1 per side). Classes with fewer images use a deterministic
leave-k-out that does not depend on the seed: with >= 3 images, the first two sorted images go
to val and test (one each) and the rest to train (8 images -> 6/1/1, 4 images -> 2/1/1); with 2
images, 1 train / 1 val; with 1 image, train only. Near-duplicate groups are merged into units
(union-find) before allocation, so all members land on one side; a unit's class is the
majority label of its members.

## Acceptance tests

Command: `python3 -m pytest tests/test_data_*.py -q` (13 tests, all CPU, no network).

| Test | What it proves |
| --- | --- |
| `test_len_and_shape_default_transform` | 192 rows load; default output is float32 `[3, 64, 60]` in [0, 1] (4 px cropped) |
| `test_label_mapping_is_zero_based` | labels are 0..5 and equal CSV label minus 1 for every sampled row; `class_counts()` matches the synthetic counts |
| `test_crop_removes_black_border` | with `crop_right_px=0` the last column is near-black; with the default crop the last column carries real texture |
| `test_channels_replicated` | `channels=3` gives three identical planes equal to the `channels=1` plane |
| `test_transforms_resize_and_normalize` | train/eval transforms resize to the requested square and apply ImageNet normalization; 1-channel variant works |
| `test_split_file_filters_rows` | `split_file` + `split` select exactly the listed file names; unknown split raises |
| `test_rejects_bad_label` | a label outside 1..6 raises |
| `test_splits_are_a_partition_and_deterministic` | two calls with seed 42 give identical dicts and byte-identical JSON; every file name appears exactly once; another seed changes the stratified part |
| `test_rare_classes_in_every_split_and_counts` | class 2 -> 6/1/1, class 5 -> 2/1/1, every class present in every split, class 6 -> 56/12/12, recorded counts match |
| `test_near_duplicate_groups_stay_together` | two images the plain split separates are forced into one split when grouped; a 3-member group also stays together; still a partition |
| `test_load_split_roundtrip_and_validation` | `load_split` returns what `make_splits` wrote and rejects a JSON with a file name in two splits |
| `test_cli_writes_split` | the `python -m semdefect.data.splits` CLI reproduces the library result |
| `test_verify_dataset_script` | `scripts/verify_dataset.py` runs on the synthetic root; JSON has all expected keys; border histogram reproduces 3 px for defects and 2 px for class 6 |

## Midpoint deliverable for Nov 13

1. `docs/DATASET_NOTES.md` with the Unverified rows filled from the real data: native (w, h)
   distribution, exact counts for classes 1, 3, 4, 6, mean bytes per file, and the measured
   border width histogram (confirming 3 px vs 2 px, or correcting it).
2. A committed `splits/carinthia_seed42.json` produced by
   `python -m semdefect.data.splits --csv data/carinthia.csv --out splits/carinthia_seed42.json --seed 42 --near-dup-report results/verify_report.json`.
3. The committed `results/verify_report.json` from `scripts/verify_dataset.py --root . --out results/verify_report.json`,
   with the number of near-duplicate pairs and whether any cross class boundaries.
4. A sentence in the midpoint report stating the 4 px right crop and why.

Steps after `data.zip` arrives (owner): unzip so that `data/carinthia.csv` and `data/images/`
sit under the repo root (or pass `--root`), run the verify script, read the border histogram
(if any class shows borders wider than 4 px, raise `crop_right_px`), run the split CLI with the
report, then commit both JSON files and the notes update.

## Open decisions

Rare-class policy (DATASET_NOTES consequence 2). The split code implements (a) by default
and the policy string records it:

- (a) Stratified for well-populated classes, 1 val + 1 test for classes 2 and 5. Report macro-F1
  over six classes and over the four populated classes; use the four-class number for the
  "no more than 1 point lost" target. This is what is implemented.
- (b) Merge classes 2 and 5 into one "rare" class. Not implemented; would change
  `NUM_CLASSES`, so it needs an INTERFACE_REQUESTS note before anyone does it.
- (c) Keep 2 and 5 in train only, report recall on the handful held out. Reachable by calling
  `make_splits(..., min_stratify=...)` plus a post-filter, but not implemented as an option.

Note: DATASET_NOTES says "k=1 for class 5"; the brief from the project lead asked for 2/1/1
on the 4-image class, which is what is implemented (one held out for val and one for test).
If the team prefers k=1 (3/1/0 or 3/0/1), change the rare branch in `splits.py`; one line.

Second open point: near-duplicate threshold. dhash Hamming <= 2 is a guess; on the real data,
inspect a few reported pairs and tighten or loosen `--max-hamming` before committing the split.

## Owner suggestion

Sharvin (data and teacher weeks, Oct 20 to Nov 2 per the proposal timeline). The code is
ready; the remaining work is running two commands on the downloaded data and editing one
table.
