# Dataset notes (verified 2026-10-26, no data downloaded yet)

## Carinthia (primary)

Source: Zenodo record 10715190, https://zenodo.org/records/10715190 (API metadata fetched directly).

| Claim in proposal | Verified value | Status |
| --- | --- | --- |
| 4,591 images | 4,591 rows in `carinthia.csv`, per the record's own `carinthia_dataset.html` | Verified |
| 134 MB | `data.zip` = 133,840,870 bytes; `carinthia_dataset.html` = 2.6 MB | Verified |
| CC BY 4.0 | license id `cc-by-4.0` | Verified |
| 6 classes, uneven | Labels are integers 1..6. Class 2 has 8 images, class 5 has 4 images (stated in the HTML). Class 6 is "no defect" (tool misalignment images). (Superseded 2026-11-03: measured counts make class 3 the majority; see the measured section below.) Counts for classes 1, 3, 4, 6 are shown only as a bar chart; exact numbers come from the CSV after download | Partly verified |
| Native image dimensions | NOT stated anywhere in the record text. About 29 KB per JPEG on average; example figures render roughly square. Must be measured after download with `scripts/verify_dataset.py` | Unverified |
| File format | JPEG, grayscale, names are 32-hex hashes under `data/images/` | Verified |
| Wafer / lot / tool grouping | None. The CSV has only `image_path`, `file_name`, `label`. No metadata to build group-aware splits | Verified (absent) |
| Known artifacts | Defects are usually centered. Classes 1 to 5 have a 3 px black border on the right edge; class 6 has a 2 px border. Some images show a square framing artifact below the defect | Verified from the HTML |

Consequences for the project:

1. The right-edge border width leaks the label (3 px for defect classes vs. 2 px for class 6). Any model can
   learn "border width = class 6". The data module must crop the right 4 px off every image (or mask them)
   before training and benchmarking, and the midpoint report must state this.
2. With 8 and 4 images, classes 2 and 5 cannot be split train/val/test in any meaningful way. Macro-F1 over
   six classes will be dominated by noise on these two. Options (decide at the team level, record in PLAN.md):
   a. Report macro-F1 over all six classes AND over the four well-populated classes; use the four-class
      number for the "no more than 1 point lost" target.
   b. Merge classes 2 and 5 into a single "rare" class (still noisy).
   c. Keep 2 and 5 in train only and report them as recall-at-k on the handful of held-out examples.
   The split code implements (a) as default: stratified split for classes with >= 20 images; for classes
   with fewer, a fixed leave-k-out (k=2 for class 2, k=1 for class 5) so that val and test each see at
   least one example, and the policy string records it.
3. No wafer ids means we cannot rule out near-duplicate images from the same wafer landing on both sides of
   a split. `scripts/verify_dataset.py` computes perceptual hashes and reports near-duplicate pairs across
   splits; if any are found, the split code moves them to the same side.
4. The 10x throughput target depends on the native resolution. If the images are 128 px, the FP32 ViT-B/14
   baseline at 224 px will be fast already and the 10x gap must come mostly from the student's size, not
   from token count. Recheck the targets after the first profile.

## NFFA-Europe 100% SEM (secondary, high-resolution study)

Source: B2SHARE record https://b2share.eudat.eu/records/862nr-cn036 (page fetched 2026-10-26).

| Claim in proposal | Verified value | Status |
| --- | --- | --- |
| 21,169 images, 10 classes, about 13.6 GB | Current record: 25,430 images, 10 categories, 16.7 GB total (per-category .tar archives from 81 MB to 5.9 GB). An older record (nv5nv-wz058) lists 25,430 images and 10.7 GB and carries a warning that it contains many replicas and should not be used | Proposal numbers do NOT match the live record; use 25,430 / 16.7 GB and cite the record |
| CC BY | CC BY 4.0 | Verified |
| Image dimensions | Not stated on the record page. Published descriptions of this dataset (Modarres et al., 2017) report 1024 x 768 px; confirm on one archive before relying on it | Unverified |

Consequence: do not download the whole 16.7 GB. For the resolution sweep, one or two categories
(for example Particles and Fibres) are enough to measure step time and memory vs. resolution; accuracy at
high resolution is a secondary number.

## Citations

| Reference | Verified |
| --- | --- |
| Huang et al., Semiconductor SEM Image Defect Classification Using Supervised and Semi-Supervised Learning with Vision Transformers, arXiv:2506.03345 | DOI on the arXiv page is 10.1109/ASMC64512.2025.11010396, so the ASMC 2025 venue is confirmed by the DOI, not by an explicit journal-ref line |
| Hao et al., One-for-All: Bridge the Gap Between Heterogeneous Architectures in Knowledge Distillation | NeurIPS 2023 main conference track (papers.neurips.cc, poster 72626), arXiv:2310.19444 |

## Data module notes (appended 2026-10-26, workstream 1)

- `semdefect.data.CarinthiaDataset` crops `crop_right_px=4` columns from every image before any
  transform, which removes both the 3 px and the 2 px border. Benchmarks must construct the
  dataset the same way so measured throughput includes the same input size.
- `scripts/verify_dataset.py` treats a column as black when every pixel is <= 16 (JPEG ringing
  leaves the synthetic border at values up to about 7, so an exact-zero test undercounts). It
  reports the border width histogram per class so the 3 px / 2 px claim can be confirmed or
  corrected on the real files.
- Rare-class split as implemented: class 2 (8 images) -> 6 train / 1 val / 1 test; class 5
  (4 images) -> 2 / 1 / 1. This differs from the "k=1 for class 5" wording above; see
  docs/briefs/01_data.md, Open decisions.
- Near-duplicate detection uses an 8x8 dhash with Hamming distance <= 2; the split CLI accepts the
  verify report via `--near-dup-report` and keeps each group on one side of the split.

## Measured on the real archive (2026-11-03)

Input: public Zenodo 10715190 `data.zip` (133,840,870 bytes, md5 457011cf9063e5a49751f33ea468309d,
sha256 02436de8c2d6b0c7eabdcdcf133ab5f17e59a0e3de56ebffc4cb6b2acb771490), extracted read-only to
`data_real/carinthia/`. Evidence: `results/real_data_2026-11-03/` (logs and JSON; note that `results/*/` is
git-ignored, so the coordinator must force-add or copy it if it is to be committed).

Commands (from the repo root, `OMP_NUM_THREADS=1`):

    PYTHONPATH=src python3 scripts/verify_dataset.py --root data_real/carinthia --out results/real_data_2026-11-03/verify_report.json
    PYTHONPATH=src python3 -m semdefect.data.splits --csv data_real/carinthia/data/carinthia.csv --seed 42 --near-dup-report results/real_data_2026-11-03/verify_report.json --out splits/carinthia_seed42.json
    PYTHONPATH=src python3 scripts/leak_probe.py --root data_real/carinthia --split-file splits/carinthia_seed42.json --splits train --bootstrap 1000 --out results/real_data_2026-11-03/leak_probe.json

### CSV format

`data/carinthia.csv` is semicolon-delimited (`image_path;file_name;label`) with CRLF line endings. Before this
date `read_csv_rows` assumed commas and could not parse the real file; it now detects `;` or `,` from the header.

### Counts, sizes, bytes

| Measure | Value |
| --- | --- |
| Rows | 4,591 (0 missing image files) |
| Per class (labels 1..6) | c1 55, c2 8, c3 4,008, c4 289, c5 4, c6 227 |
| Image size | 480 x 480 for all 4,591 images, and for every class |
| Mode | `L` (8-bit grayscale) for all 4,591 images, and for every class |
| Mean bytes per file | 31,849.6 overall; c1 33,519.9, c2 32,759.1, c3 31,529.2, c4 35,680.5, c5 37,059.2, c6 32,101.1 |
| Byte-identical duplicate files | 0 |

### Right-border width (uncropped image, column black when every pixel <= 16)

| Class | width: count |
| --- | --- |
| c1 | 3 px: 54, 2 px: 1 |
| c2 | 3 px: 8 |
| c3 | 3 px: 4,008 |
| c4 | 3 px: 288, 1 px: 1 |
| c5 | 3 px: 4 |
| c6 | 2 px: 213, 3 px: 14 |

### Claims contradicted or refined by these measurements

| Earlier claim (this file, PLAN.md, or proposal) | Measured | Status |
| --- | --- | --- |
| "Class 6 is 'no defect' and is the majority" (table above, and briefs/01_data.md) | Class 3 is the majority: 4,008 of 4,591 (87.3%). Class 6 has 227 | CONTRADICTED |
| "Classes 1 to 5 have a 3 px border; class 6 has 2 px" | Holds for 4,574 of 4,591 images. Exceptions: 14 c6 images with 3 px, 1 c1 with 2 px, 1 c4 with 1 px | Mostly holds; 16 exceptions |
| Native size unknown; "about 128 px" risk in PLAN.md | 480 x 480 for every image | Resolved; the 128 px risk does not apply |
| Near-duplicate check: dhash8 Hamming <= 2 keeps duplicates on one side | Not a valid duplicate detector on this data (next section) | CONTRADICTED; replaced |

### Near duplicates: coarse screen vs validated detector

Coarse screen (the original method; kept under the existing JSON keys for the record): 8x8 dhash on the image
with the right 4 px removed, Hamming <= 2. Result: 139,778 pairs (distance 0: 7,244, 1: 37,062, 2: 95,472),
83 across classes; union-find gives 25 groups with size counts {2: 17, 3: 5, 4: 1, 172: 1, 3123: 1}, 3,348
images in groups, one mixed-class group (the 3,123 group: c3 3,100, c4 14, c6 9; the 172 group is all c6).
Used for the split, this forced c3 val to 303 (target 605) and c6 val to 13 (target 33).

Validity check (`results/real_data_2026-11-03/near_dup_validation/`: scripts, `validation.log`, montages):

- Full-resolution Pearson r on the cropped image, 150 sampled pairs each: dhash distance 0 median 0.790
  (5th to 95th percentile 0.618 to 0.864); distance 1 median 0.771; distance 2 median 0.758; random c3 pairs
  median 0.460; random pairs of any class median 0.360. So hash-linked pairs are more alike than random pairs,
  but not copy-level.
- Visual check (`montage_hp128_top3_and_dhash8_d0_pairs.png`, rows 4 to 6): three random dhash distance-0
  pairs show visibly different particles on similar backgrounds. The 8x8 thumbnail is dominated by background
  shading.
- A finer hash (dhash 16x16, Hamming <= 8; scratch run in this session, output not saved in the evidence
  directory) still chained: 509 pairs, 48 groups, largest 262.
- Plain 64x64 correlation is also shading-driven: 8,959 pairs have r >= 0.98.
- Background-only (centre masked) high-pass correlation picks up a shared scan-line pattern: a mode of about
  21,800 pairs at r 0.40 to 0.50, and the top pairs are different defects (`montage_background_corr_pairs.png`).

Validated detector (now in `scripts/verify_dataset.py`, keys `verified_*`), on the cropped image:
stage 1 is whole-image high-pass correlation at 128x128 (box resize minus Gaussian blur, sigma 4), giving
candidates with r >= 0.6: 1,185 pairs out of 10.5 M (max 0.840). Stage 2 is full-resolution Pearson r after a
sigma 2 Gaussian denoise, keeping r >= 0.975. The threshold sits in the observed gap: the top candidate has
r 0.983 and is visibly the same pit imaged twice (c4 `6830f9ceb59a485681c6f5392493edc9.jpg` and
`b76d11f40521489ca4d2bf47804d81d1.jpg`); the next eight candidates (r 0.970 down to 0.960) all show different
particles (`montage_candidates_rank2to9.png`). Result: 1 verified pair, 1 group of size 2, 0 across classes.
Limits: the visual judgements were made by the agent on thumbnails, not by a domain expert; recall is not
measured, and re-captures with a large shift or zoom would not be found by this detector.

### Split (splits/carinthia_seed42.json)

Built from the verified groups (`near_duplicate_source` = `verify_report.json:verified_near_duplicate_groups`);
the 25 dhash groups are recorded in the verify report but not used. 0 oversize units, 0 warnings. File sha256
4431a2848ce6ddc8ba2243e40aab3286d0cf0f07cd1708160dd978f331f2b05d.

| Class | train | val | test |
| --- | --- | --- | --- |
| c1 | 39 | 8 | 8 |
| c2 | 6 | 1 | 1 |
| c3 | 2,806 | 601 | 601 |
| c4 | 203 | 43 | 43 |
| c5 | 2 | 1 | 1 |
| c6 | 159 | 34 | 34 |
| total | 3,215 | 688 | 688 |

The verified pair (both c4) is in train. `CarinthiaDataset` loads the real train split: native 480 x 480 gives
(3, 480, 476) after the 4 px crop, and the default eval transform at 224 gives (3, 224, 224) float32
(`dataset_load_check.log`). The eval transform resizes 480 x 476 to a square, so the aspect ratio changes slightly.

### Leak probe (train split only, 3,215 images; test images never read)

Logistic regression on per-column (or per-row) mean and std of 16-pixel edge strips, 5-fold stratified CV,
class-stratified bootstrap (1,000) 95% CI, paired across strips. Runtime 25.8 s.

| Strip | c6 vs rest AUC [95% CI] | macro OvR AUC (c1, c3, c4, c6) [95% CI] |
| --- | --- | --- |
| right, cropped | 0.993 [0.987, 0.997] | 0.894 [0.869, 0.916] |
| left (control) | 0.986 [0.971, 0.997] | 0.921 [0.903, 0.935] |
| top, cropped | 0.992 [0.977, 1.000] | 0.902 [0.875, 0.926] |
| bottom, cropped | 1.000 [0.999, 1.000] | 0.928 [0.912, 0.942] |
| right 4 cols, cropped | 0.990 [0.982, 0.996] | 0.898 [0.875, 0.918] |
| left 4 cols (control) | 0.979 [0.964, 0.991] | 0.918 [0.904, 0.931] |
| right, UNCROPPED (positive control) | 1.000 [1.000, 1.000] | 0.911 [0.889, 0.929] |

Paired difference, right minus left: c6 +0.007 [-0.005, +0.022]; macro -0.026 [-0.048, -0.005].
Right 4 cols minus left 4 cols: c6 +0.011 [-0.003, +0.027]. Bottom minus left: c6 +0.014 [+0.003, +0.028].

Reading, under the probe's own rules: the positive control is detected (AUC 1.000), and the cropped right strip
is not above the left control, so this probe gives no evidence of border-specific leakage after the 4 px crop.
That is not proof of no leakage. The control has little headroom: class 6 is already separable from the
LEFT edge at AUC 0.986, so edge content differs strongly by class and a small right-specific leak could hide
under that ceiling. The positive control's margin over the left control is only +0.014 [+0.003, +0.029].
The bottom strip is flagged by the rule (c6 +0.014 over left); the record notes a square framing artifact below
the defect in some images, which is a content cue rather than the right border, but it is a possible shortcut
worth a saliency check after training.
