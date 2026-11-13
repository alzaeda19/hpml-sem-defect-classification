#!/usr/bin/env bash
# Replace the UNVERIFIED_SET_ME partition placeholder in every scripts/slurm/*.sbatch file.
#
# Run only AFTER verifying the partition on a Greene login node:
#   sinfo -o "%P %G %a"
#   sacctmgr show assoc user=$USER format=account,partition
#
# Usage (from the repo root):
#   bash scripts/greene/set_partition.sh <partition> [<gres>]
#   bash scripts/greene/set_partition.sh c12m85-a100-1            # keeps --gres=gpu:a100:1
#   bash scripts/greene/set_partition.sh c12m85-a100-1 gpu:1      # also rewrites the --gres line
#
# Pass <gres> when the GRES column of `sinfo -o "%P %G"` for your partition does not list an `a100` type.
# Prints a diff and edits files in place; `git checkout scripts/slurm/` undoes it.
set -euo pipefail

PART="${1:-}"
GRES="${2:-}"
SLURM_DIR="scripts/slurm"

if [[ ! -f pyproject.toml || ! -d "$SLURM_DIR" ]]; then
  echo "error: run from the repo root (no pyproject.toml or $SLURM_DIR here)" >&2
  exit 2
fi
if [[ -z "$PART" ]]; then
  echo "usage: bash scripts/greene/set_partition.sh <partition> [<gres>]" >&2
  exit 2
fi
if [[ ! "$PART" =~ ^[A-Za-z0-9_,.-]+$ || "$PART" == *UNVERIFIED* ]]; then
  echo "error: '$PART' does not look like a Slurm partition name" >&2
  exit 2
fi
if [[ -n "$GRES" && ! "$GRES" =~ ^[A-Za-z0-9_:.-]+$ ]]; then
  echo "error: '$GRES' does not look like a GRES spec (for example gpu:1 or gpu:a100:1)" >&2
  exit 2
fi

shopt -s nullglob
files=("$SLURM_DIR"/*.sbatch)
if (( ${#files[@]} == 0 )); then
  echo "error: no sbatch files in $SLURM_DIR" >&2
  exit 2
fi

changed=0
for f in "${files[@]}"; do
  before="$(cat "$f")"
  sed -i "s/^#SBATCH --partition=UNVERIFIED_SET_ME\$/#SBATCH --partition=${PART}/" "$f"
  if [[ -n "$GRES" ]]; then
    sed -i "s/^#SBATCH --gres=.*\$/#SBATCH --gres=${GRES}/" "$f"
  fi
  if [[ "$before" != "$(cat "$f")" ]]; then
    changed=$((changed + 1))
  fi
done

echo "updated $changed of ${#files[@]} sbatch files"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git --no-pager diff --stat -- "$SLURM_DIR" || true
fi
grep -n "^#SBATCH --partition=\|^#SBATCH --gres=" "${files[@]}"

if grep -q "UNVERIFIED_SET_ME" "${files[@]}"; then
  echo "warning: some files still contain UNVERIFIED_SET_ME (non-standard placeholder line?)" >&2
  exit 1
fi
