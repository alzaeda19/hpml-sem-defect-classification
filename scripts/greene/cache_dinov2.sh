#!/usr/bin/env bash
# Pre-download the DINOv2 ViT-B/14 backbone into HF_HOME on a node WITH network (a Greene login node),
# then prove it loads with HF_HUB_OFFLINE=1, which is how the sbatch scripts run on compute nodes.
#
# Usage (from the repo root, with the project environment active):
#   bash scripts/greene/cache_dinov2.sh
#
# HF_HOME defaults to the same value the sbatch scripts use: ${SCRATCH:-$HOME}/hf_cache.
set -euo pipefail

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_cache}"
TIMM_NAME="vit_base_patch14_dinov2"
mkdir -p "$HF_HOME"
echo "== HF_HOME=$HF_HOME"

echo "== downloading $TIMM_NAME (online)"
HF_HUB_OFFLINE=0 python - <<PY
import timm
m = timm.create_model("$TIMM_NAME", pretrained=True)
print("ok: downloaded", "$TIMM_NAME", sum(p.numel() for p in m.parameters()), "params")
PY

echo "== reloading with HF_HUB_OFFLINE=1 (what compute nodes see)"
HF_HUB_OFFLINE=1 python - <<PY
import timm
m = timm.create_model("$TIMM_NAME", pretrained=True)
print("ok: offline load works,", sum(p.numel() for p in m.parameters()), "params")
PY

echo "done. Keep HF_HOME=$HF_HOME exported (or unset, to use the same default) when you sbatch."
