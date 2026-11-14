# results/

Every run writes one directory here, named after the run, and the midpoint and final reports quote numbers
only from files in these directories.

## Per-run layout

```
results/<run_name>/
  config.yaml       the exact config used (after --set overrides), written first thing by the entry point
  metrics.json      from semdefect.common.metrics.classification_report(...).as_dict(): accuracy, macro_f1,
                    weighted_f1, per_class {precision, recall, f1, support}, confusion; training runs add
                    macro_f1_4class (classes 1, 3, 4, 6), split_file, seed, epochs, best_epoch, wall_clock_s
  bench.csv         benchmark runs only; columns exactly as defined in docs/BENCH_PROTOCOL.md (workstream 5).
                    At minimum the reports need: model, precision, device, batch size, resolution, images/sec,
                    p50 and p99 latency, peak GPU memory
  log.txt           optional stdout capture from the Slurm job
  checkpoints/      optional *.pt / *.onnx / *.engine (always git-ignored)
```

Run name convention: `<stage>_<model>_<key settings>`, for example `teacher_fp32_224`,
`distill_effnetb0_t4_a0.7`, `quant_ptq_cpu`, `quant_qat_cpu`, `bench_student_int8_trt`. Append `_seed<N>` when
more than one seed is run. Put the device in the name whenever it is not the A100 (`_cpu`), so a CPU number
is never mistaken for a GPU number.

## What is committed

`.gitignore` ignores `results/*/` (every run directory) and keeps only this README. Summaries that the reports
need are committed explicitly with `git add -f results/<run_name>/metrics.json results/<run_name>/config.yaml
results/<run_name>/bench.csv`. Never force-add checkpoints, ONNX files, engines or logs.

A number may appear in `docs/midpoint_report_template.md` or the final report only if the file it came from is
committed, and the report cites the path.

## Dated snapshots (committed)

Each snapshot folder keeps its logs at the top and its run directories under `artifacts/<run_name>/`.

| Folder | What | Device |
| --- | --- | --- |
| `synthetic_cpu_2026-11-03/` | end-to-end pipeline on the synthetic dataset | CPU |
| `real_data_2026-11-03/` | Carinthia verify report, splits, leak probe, near-duplicate check | CPU |
| `smoke_default_paths_2026-11-03/` | tiny real-data runs through the canonical paths | CPU |
| `a100_2026-11-13/` | first GPU run: teacher (default config collapsed; unweighted diagnostic 0.974 val macro-F1(4)), profile, FP32 benchmark. Read its README before quoting numbers | A100 |
