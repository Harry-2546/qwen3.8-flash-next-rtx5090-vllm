#!/bin/bash
# Builds the 24 patched files that serve.sh mounts, from the unmodified image and four files in
# llm-inference-bench/pc2/recipe-2026-12-08 (port1b7d.diff, hc120.diff, phase_split.py, speed1208.diff).
#
#   ./build_patches-2026-12-08.sh PATCH_DIR RECIPE_DIR
#
# PATCH_DIR is created and must not exist yet. Needs docker and patch. No GPU is used.
set -euo pipefail
IMG=vllm/vllm-openai:nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84
SITE=usr/local/lib/python3.14/dist-packages
OUT="${1:?usage: build_patches-2026-12-08.sh PATCH_DIR RECIPE_DIR}"
RECIPE="$(cd "${2:?usage: build_patches-2026-12-08.sh PATCH_DIR RECIPE_DIR}" && pwd)"
DIFFS=(port1b7d.diff hc120.diff speed1208.diff)
for f in "${DIFFS[@]}" phase_split.py; do
  [ -f "$RECIPE/$f" ] || { echo "missing $RECIPE/$f"; exit 1; }
done
[ ! -e "$OUT" ] || { echo "$OUT already exists"; exit 1; }

# The image's own copies of every file the diffs touch. d7opt.py and d7pre.py are new
# top-level modules (our decode kernels), so the image has no copy of them.
FILES=$(for d in "${DIFFS[@]}"; do sed -n 's|^+++ b/||p' "$RECIPE/$d"; done | sort -u | grep -v '^d7')
mkdir -p "$OUT"
docker run --rm --entrypoint tar "$IMG" -C "/$SITE" -cf - $FILES | tar -xf - -C "$OUT"

# speed1208.diff is relative to the result of the first two, so the order matters.
for d in "${DIFFS[@]}"; do
  patch -d "$OUT" -p1 --no-backup-if-mismatch < "$RECIPE/$d"
done
cp "$RECIPE/phase_split.py" "$OUT/vllm/model_executor/kernels/linear/phase_split.py"

n=$(find "$OUT/vllm" "$OUT/flashinfer" -name '*.py' | wc -l)
[ "$n" -eq 22 ] || { echo "expected 22 files under vllm/ and flashinfer/ in $OUT, got $n"; exit 1; }
for f in d7opt.py d7pre.py; do [ -f "$OUT/$f" ] || { echo "missing $OUT/$f"; exit 1; }; done
echo "built $((n + 2)) patched files in $OUT"
