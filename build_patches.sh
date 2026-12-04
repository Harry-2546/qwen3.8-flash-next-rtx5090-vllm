#!/bin/bash
# Builds the 17 patched files that serve.sh mounts, from the unmodified image and three files in
# llm-inference-bench/pc2/recipe-2026-12-04 (port1b7d.diff, hc120.diff, phase_split.py).
#
#   ./build_patches.sh PATCH_DIR RECIPE_DIR
#
# PATCH_DIR is created and must not exist yet. Needs docker and patch. No GPU is used.
set -euo pipefail
IMG=vllm/vllm-openai:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84
SITE=usr/local/lib/python3.14/dist-packages
OUT="${1:?usage: build_patches.sh PATCH_DIR RECIPE_DIR}"
RECIPE="$(cd "${2:?usage: build_patches.sh PATCH_DIR RECIPE_DIR}" && pwd)"
for f in port1b7d.diff hc120.diff phase_split.py; do
  [ -f "$RECIPE/$f" ] || { echo "missing $RECIPE/$f"; exit 1; }
done
[ ! -e "$OUT" ] || { echo "$OUT already exists"; exit 1; }

# The image's own copies of every file the two diffs touch.
FILES=$(cat "$RECIPE/port1b7d.diff" "$RECIPE/hc120.diff" | sed -n 's|^+++ b/||p' | sort -u)
mkdir -p "$OUT"
docker run --rm --entrypoint tar "$IMG" -C "/$SITE" -cf - $FILES | tar -xf - -C "$OUT"

patch -d "$OUT" -p1 --no-backup-if-mismatch < "$RECIPE/port1b7d.diff"
patch -d "$OUT" -p1 --no-backup-if-mismatch < "$RECIPE/hc120.diff"
cp "$RECIPE/phase_split.py" "$OUT/vllm/model_executor/kernels/linear/phase_split.py"

n=$(find "$OUT/vllm" "$OUT/flashinfer" -name '*.py' | wc -l)
[ "$n" -eq 17 ] || { echo "expected 17 files in $OUT, got $n"; exit 1; }
echo "built $n patched files in $OUT"
