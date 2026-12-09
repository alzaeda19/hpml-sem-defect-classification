# KD sweep handoff for Sharvin

**Status on 9 December 2026: 0 of 9 comparative cells verified complete.** In the last available Burst snapshot of array **67702**, task 0 was configuring, task 7 was requeued and held after user environment retrieval failed, and the remaining tasks were pending. This is a historical snapshot. Job 41659 produced a trained teacher and one KD student at T=4 and α=0.7. That earlier student is a reference only. The nine-cell comparison has no verified winner.

## Recover anything Burst finished

From a Burst shell, first inspect the existing allocation and outputs. These commands submit no work.

```bash
squeue -r -j 67702 -o '%i %T %M %R'
sacct -X -j 67702 -o JobID,State,ExitCode,Elapsed,NodeList
stage="${SCRATCH:?}/hpml-sem-stage-2026-11-23"
ls -d "$stage"/sem-followup-runs-v1/kd-* 2>/dev/null
```

From a checkout of this branch, point the summary command at the old output root. It recognizes the original Burst worker’s directory layout and reports missing grid coordinates. If the array is still active, coordinate ownership before starting those cells on another GPU. To combine recovered and new cells, place each successful original `kd-*/` directory (including its exit receipt and student metrics) alongside the new cell directories in your private results folder. Keep failed attempts separately for diagnosis.

## Prepare one CUDA worker

Clone the private repository with your own GitHub access. On a shared machine choose a new destination. On Burst you can set `SEM_REPO` to the existing restored checkout and run the scripts from the handoff branch. The runner checks the tracked training implementation and config against commit `7b8a6aa406ed56c7f135c949b35459073794f64e`, used for array 67702.

```bash
git clone --branch kd-sweep-handoff https://github.com/alzaeda19/hpml-sem-defect-classification.git sem-kd-handoff
cd sem-kd-handoff
bash scripts/kd-sweep/run.sh plan
```

Use the project Python environment with CUDA-enabled PyTorch, torchvision, timm and the project dependencies. Prefer the same cached pretrained EfficientNet-B0 initialization and package versions as the original run. Use one visible CUDA GPU with enough memory for batch 64 at 224 px. Record any hardware or software difference when combining results. Jobs on Burst used an A100-SXM4-40GB. No Slurm or Jupyter service is needed for the portable runner.

Under the training checkout, stage or symlink these authorized inputs from the existing project staging area. The seed-42 split is already tracked. The project Python environment also needs access to the existing pretrained student cache through `HF_HOME` and/or `TORCH_HOME`. On Burst these default to the scratch cache directories. The teacher is strictly loaded from the trained job 41659 checkpoint. The preflight verifies these SHA-256 digests and builds the pretrained student once on CPU.

| Input relative to the training checkout | SHA-256 |
| --- | --- |
| `results/semdefect_diag_20261123_seed42_j41659_teacher/best.pt` | `5339e7af602056593cde73158b71e7618d1d6fc1a507ccc18e99c3004549fc84` |
| `data_real/carinthia/data/carinthia.csv` and its referenced images under `data_real/carinthia/` | CSV `040ea33ca45fc9dcd74fde2e811b1b576879d00afd1ba4383dc9dc01b0328905` |
| `splits/carinthia_seed42.json` | `4431a2848ce6ddc8ba2243e40aab3286d0cf0f07cd1708160dd978f331f2b05d` |

## Run the missing cells

With the project environment active, set a persistent, private results location outside your checkout. `SEM_PYTHON` can select a different interpreter. On Burst set it to `$SCRATCH/venvs/semdefect/bin/python` and set `SEM_REPO` to `$stage/restored-repo`.

```bash
export SEM_KD_RUNS="$HOME/sem-kd-sweep-results"
bash scripts/kd-sweep/run.sh check
bash scripts/kd-sweep/run.sh summary
# Example: run cell 0 if it is still missing and no longer owned by another job.
bash scripts/kd-sweep/run.sh run 0
```

Run each remaining index the same way. The index mapping is identical to Burst array 67702.

| Temperature | α = 0.5 | α = 0.7 | α = 0.9 |
| ---: | ---: | ---: | ---: |
| 2 | 0 | 1 | 2 |
| 4 | 3 | 4 | 5 |
| 8 | 6 | 7 | 8 |

Each cell trains a freshly initialized EfficientNet-B0 with the same seed (42), pretrained initialization, batch size (64), teacher and 30-epoch budget. α weights the temperature-scaled KL term and 1−α weights hard-label cross-entropy. Class weights are disabled, and selection uses only the approved Carinthia validation split. The frozen test is closed. The runner preserves existing cell directories. Inspect failures and move a partial cell to a separate archive before explicitly retrying it.

## Aggregate and report

```bash
bash scripts/kd-sweep/run.sh summary > kd-validation.csv
```

The CSV contains each completed cell’s validation four- and six-class macro-F1, accuracy, loss, best epoch and teacher gap. The summary prints the number of complete cells and the missing coordinates to stderr. Its ordering uses descending four-class macro-F1 and ascending validation loss for ties. Report the full grid, the selected (T, α), its four-class F1 gap from the teacher, and training hardware. Keep the CSV provisional until it says **9/9 complete**. Store checkpoints, raw data and caches in approved private storage. Only push reviewed summaries to a project branch.
