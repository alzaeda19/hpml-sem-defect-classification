#!/usr/bin/env bash
# Pack every small result file (json, csv, yaml, txt, md, log) into one archive to download from the HPC.
# Weights (.pt), ONNX graphs and TensorRT engines are left out on purpose (large, and never committed).
#
# Usage (from the repo root): bash scripts/hpc/pack_results.sh   ->  hpc_results_<date>.tar.gz in the repo root
set -euo pipefail

if [[ ! -d results ]]; then
  echo "error: run from the repo root (no results/ folder here)" >&2
  exit 2
fi
OUT="hpc_results_$(date +%Y%m%d_%H%M).tar.gz"
find results \( -name '*.json' -o -name '*.csv' -o -name '*.yaml' -o -name '*.txt' -o -name '*.md' \
  -o -name '*.log' -o -name '*.tsv' \) -size -20M -print0 | tar --null -czf "$OUT" --files-from=-
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)); download it from the Jupyter file browser"
tar -tzf "$OUT" | sed -n '1,40p'   # sed reads to the end; head would SIGPIPE tar and fail the script under pipefail
