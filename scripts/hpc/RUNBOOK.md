# Runbook: run the SEM defect project on an NYU HPC A100 (Jupyter / Open OnDemand terminal)

Hand this file to whoever (or whichever assistant) is helping you on the HPC. It is self-contained.

## What this project is

ECE-GY 9143 HPML project: fine-tune a DINOv2 ViT-B/14 "teacher" on the Carinthia SEM defect dataset, distill it
into a small EfficientNet-B0 "student", quantize the student to INT8 (PTQ vs QAT), and benchmark speed and memory
on one A100. All code exists and passes 178 CPU tests; **nothing has run on a GPU yet**. This runbook does the first
GPU runs and writes every result to files automatically.

## Rules (please follow them)

1. Do not change hyperparameters, configs or code to "make it work" without writing down what changed and why in
   `results/hpc_logs/CHANGES.md`. Environment fixes (modules, pip, paths) are fine.
2. Never pass `--eval-test` and never evaluate on the test split. It is reserved for one final evaluation.
3. Never commit or upload `*.pt`, `*.onnx` or `*.engine` files. Only the small result files (the pack script does this).
4. If a stage fails, read its log in `results/hpc_logs/`, fix the cause, and rerun the same command. Finished stages
   are skipped automatically.

## Step 0: start the session

In Open OnDemand, start an interactive session (JupyterLab) with **partition `c12m85-a100-1`, 1 GPU** (the course
setting), and ask for at least **4 hours**, 8 CPUs, 32 GB or more RAM. Open a terminal inside it.

## Step 1: get the code onto the cluster

Upload `semdefect_hpc.bundle` (a git bundle: the full repo with history) through the Jupyter file browser, then:

```bash
cd "${SCRATCH:-$HOME}"
git clone -b sharvin/hpc-pipeline semdefect_hpc.bundle hpml-sem-defect-classification
cd hpml-sem-defect-classification
git log --oneline -1            # note this commit hash; every result records it in provenance.json
```

## Step 2: Python environment (once)

```bash
bash scripts/hpc/setup_env.sh                                  # venv on scratch + pip install + GPU check
source "${SCRATCH:-$HOME}/venvs/semdefect/bin/activate"        # do this in every new terminal
```

It must end with `GPU visible: True` and an A100 name. If it does not, see Troubleshooting.

## Step 3: run part 1 (the teacher baseline: the critical path)

Run it in the background so a closed browser tab does not kill it:

```bash
nohup bash scripts/hpc/run_pipeline.sh part1 > run_part1.out 2>&1 &
tail -f run_part1.out           # Ctrl+C stops watching, not the run
```

Part 1 stages, in order (each writes `results/hpc_logs/<NN>_<stage>.log`):

| Stage | What it does | Output |
| --- | --- | --- |
| check | Python >= 3.10, torch sees the GPU, prints GPU name | log only |
| data | downloads Carinthia from Zenodo, checks size + md5, safe unzip, 4,591 rows | `data_real/carinthia/` |
| weights | caches DINOv2 and proves it loads offline | `$HF_HOME` |
| preflight | read-only readiness check (CSV hash must match the committed split) | log only |
| tests | CPU test suite as an environment check (a failure is logged, does not stop the run) | log only |
| teacher_smoke | 1-epoch teacher run on the GPU, to catch GPU-only bugs cheaply | `results/teacher_gpu_smoke/` |
| teacher | full teacher fine-tune, 15 epochs, 224 px, bf16 autocast | `results/teacher_dinov2_224/` (metrics.json, best.pt) |
| teacher_profile | inference profile, batch 32, FP32 and bf16, PyTorch Profiler kernel table | `results/teacher_profile_dinov2_vitb14_224_{fp32,bf16}/` |
| teacher_bench | FP32 eager benchmark, batch 1 to 64, p50/p99, images/s, peak memory | `results/bench_teacher_dinov2_224/bench.csv` |

Rough time on an A100 (estimates, not measured): setup stages 10 to 20 min, teacher 15 to 45 min, profile and
benchmark 10 min.

At the end it prints and writes **`results/hpc_summary.md`** (and `results/hpc_summary.json`) with every number.

## Step 4 (optional, coordinate with teammate Zayed first): part 2

```bash
nohup bash scripts/hpc/run_pipeline.sh part2 > run_part2.out 2>&1 &
```

| Stage | What it does | Output |
| --- | --- | --- |
| distill | EfficientNet-B0 student distilled from the teacher (T=4, alpha=0.7, 30 epochs) | `results/distill_effb0/` |
| distill_ce | same student with labels only (alpha=0), to show what distillation adds | `results/distill_effb0_ce_only/` |
| student_bench | student FP32 eager and torch.compile benchmarks (same harness as the teacher) | `results/bench_student_effb0*/` |
| quant | PTQ (0 training steps) vs QAT (300 steps) vs FP32 control (300 steps); ONNX export; val accuracy of each graph | `results/export_effb0/` |

## Step 5: bring the results back

```bash
bash scripts/hpc/pack_results.sh      # -> hpc_results_<date>.tar.gz (json/csv/yaml/log/md only, no weights)
```

Download the `.tar.gz` from the Jupyter file browser. Also copy the text of `results/hpc_summary.md`.
Keep `results/teacher_dinov2_224/best.pt` on the cluster: part 2 and later benchmarks need it.

## What to record (all automatic)

- `results/hpc_summary.md`: the readable summary (teacher val macro-F1, profile, benchmark tables, student and
  quantization results when part 2 ran).
- `results/hpc_logs/stages.tsv`: every stage, status and duration.
- Per run: `metrics.json`, `config.yaml`, `provenance.json` (git commit, versions, GPU, numerics flags).
- Benchmarks: `bench.csv`, `bench_meta.json`, `bench_latencies.json`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `no Python >= 3.10 found` | load a newer Python (`module avail python`, or a conda env), or `PYTHON_BIN=/path/to/python3.11 bash scripts/hpc/setup_env.sh` |
| `GPU visible: False` but `nvidia-smi` shows a GPU | torch CUDA build newer than the driver: `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu121` (pick the cuXXX that matches `nvidia-smi`) |
| `nvidia-smi` not found / no GPU | the session is not on a GPU node: restart it with the A100 partition and 1 GPU |
| `weights` stage cannot download | this node has no internet: run `bash scripts/greene/cache_dinov2.sh` on a login node with the same `HF_HOME` |
| DataLoader worker errors or the node is very slow | `NUM_WORKERS=4 bash scripts/hpc/run_pipeline.sh part1` |
| CUDA out of memory in the teacher | `--set train.batch_size=16` is a config change: write it in CHANGES.md; run the teacher stage by hand with it |
| benchmark prints `retrying with torch_allocator` | NVML cannot see the process; rerun all bench stages with `MEM_SCOPE=torch_allocator FORCE=1` so every row uses one memory scope |
| QAT stage fails on CUDA | `QAT_DEVICE=cpu bash scripts/hpc/run_pipeline.sh quant` |
| session expired mid-run | start a new session, activate the venv, rerun the same command; finished stages are skipped (the teacher has no resume, so an interrupted teacher run restarts) |
| `unzip` or `md5sum` missing | `module load` them or install with conda; the data stage needs both |
