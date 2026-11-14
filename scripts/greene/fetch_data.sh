#!/usr/bin/env bash
# Download the Carinthia SEM dataset (Zenodo 10715190, CC BY 4.0), verify it, and unzip it into the
# canonical data root (default data_real/carinthia, which then contains data/carinthia.csv).
#
# Usage (from the repo root, on a node with outbound network, e.g. a Greene login node):
#   bash scripts/greene/fetch_data.sh [<data_root>]
#
# Safe to rerun: an existing archive is re-verified instead of re-downloaded, and an existing CSV is
# left untouched. Fails if size or md5 differ from the values recorded in STATUS.md on 2026-11-03,
# or if the archive contains absolute paths, '..' components or symlinks.
set -euo pipefail

ROOT="${1:-data_real/carinthia}"
URL="https://zenodo.org/records/10715190/files/data.zip?download=1"
EXPECT_BYTES=133840870
EXPECT_MD5=457011cf9063e5a49751f33ea468309d
EXPECT_ROWS=4591
ZIP="$ROOT/data.zip"

if [[ ! -f pyproject.toml ]]; then
  echo "error: run from the repo root (no pyproject.toml here)" >&2
  exit 2
fi
for tool in md5sum unzip; do
  command -v "$tool" >/dev/null 2>&1 || { echo "error: $tool not found" >&2; exit 2; }
done

mkdir -p "$ROOT"

if [[ ! -f "$ZIP" ]]; then
  echo "== downloading $URL -> $ZIP"
  tmp="$ZIP.part"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --progress-bar -o "$tmp" "$URL"
  else
    wget -O "$tmp" "$URL"
  fi
  mv "$tmp" "$ZIP"
else
  echo "== $ZIP already present; verifying it"
fi

size=$(wc -c < "$ZIP" | tr -d ' ')
if [[ "$size" != "$EXPECT_BYTES" ]]; then
  echo "error: $ZIP is $size bytes, expected $EXPECT_BYTES (delete it and rerun)" >&2
  exit 1
fi
md5=$(md5sum "$ZIP" | cut -d' ' -f1)
if [[ "$md5" != "$EXPECT_MD5" ]]; then
  echo "error: md5 $md5, expected $EXPECT_MD5 (delete $ZIP and rerun)" >&2
  exit 1
fi
echo "ok: size $size bytes, md5 $md5"

# Inspect entry names before extracting anything.
names=$(unzip -Z1 "$ZIP")
if grep -qE '^/|(^|/)\.\.(/|$)' <<<"$names"; then
  echo "error: archive contains absolute or '..' paths; refusing to extract" >&2
  exit 1
fi
# Symlinks show up with an 'l' file type in zipinfo's long listing.
if unzip -Z "$ZIP" | grep -qE '^l'; then
  echo "error: archive contains symlinks; refusing to extract" >&2
  exit 1
fi
echo "ok: $(wc -l <<<"$names" | tr -d ' ') entries, no absolute paths, '..' or symlinks"

CSV="$ROOT/data/carinthia.csv"
if [[ -f "$CSV" ]]; then
  echo "== $CSV already exists; not re-extracting"
else
  echo "== extracting into $ROOT"
  unzip -q -n "$ZIP" -d "$ROOT"
fi

if [[ ! -f "$CSV" ]]; then
  echo "error: $CSV not found after extraction; the archive layout changed?" >&2
  exit 1
fi
rows=$(($(grep -c . "$CSV") - 1))
if [[ "$rows" != "$EXPECT_ROWS" ]]; then
  echo "error: $CSV has $rows data rows, expected $EXPECT_ROWS" >&2
  exit 1
fi
echo "ok: $CSV with $rows rows"
echo "next: python scripts/verify_dataset.py --root $ROOT --out results/verify_dataset/report.json  (optional re-check)"
