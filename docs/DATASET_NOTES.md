# Dataset notes (verified 2026-10-26, no data downloaded yet)

## Carinthia (primary)

Source: Zenodo record 10715190, https://zenodo.org/records/10715190 (API metadata fetched directly).

| Claim in proposal | Verified value | Status |
| --- | --- | --- |
| 4,591 images | 4,591 rows in `carinthia.csv`, per the record's own `carinthia_dataset.html` | Verified |
| 134 MB | `data.zip` = 133,840,870 bytes; `carinthia_dataset.html` = 2.6 MB | Verified |
| CC BY 4.0 | license id `cc-by-4.0` | Verified |
| 6 classes, uneven | Labels are integers 1..6. Class 2 has 8 images, class 5 has 4 images (stated in the HTML). Class 6 is "no defect" (tool misalignment images) and is the majority. Counts for classes 1, 3, 4, 6 are shown only as a bar chart; exact numbers come from the CSV after download | Partly verified |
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
