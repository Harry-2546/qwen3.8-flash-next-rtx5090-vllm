#!/bin/bash
# Builds the 73 files that serve.sh mounts (production config of 2026-12-23), from the unmodified
# image and llm-inference-bench/pc2/recipe-2026-12-23: five diffs against the image's own files,
# our new modules, and SHA256SUMS to check the result.
#
#   ./build_patches.sh PATCH_DIR RECIPE_DIR
#
# PATCH_DIR is created and must not exist yet. Needs docker, patch and sha256sum. No GPU is used.
# The 12-08 set is built by build_patches-2026-12-08.sh.
set -euo pipefail
IMG=vllm/vllm-openai:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247
SITE=usr/local/lib/python3.14/dist-packages
OUT="${1:?usage: build_patches.sh PATCH_DIR RECIPE_DIR}"
RECIPE="$(cd "${2:?usage: build_patches.sh PATCH_DIR RECIPE_DIR}" && pwd)"
DIFFS=(backports-c389.diff fixes-c389.diff collectives-c389.diff kernels-c389.diff model-specdec-c389.diff)
MODULES=(d7opt.py d7pre.py d50k.py d73.py d75k.py d100k.py d73k/__init__.py d73k/dense_bf16_gemm_warp_splitk.py)
for f in "${DIFFS[@]}" SHA256SUMS; do
  [ -f "$RECIPE/$f" ] || { echo "missing $RECIPE/$f"; exit 1; }
done
for f in "${MODULES[@]}"; do
  [ -f "$RECIPE/modules/$f" ] || { echo "missing $RECIPE/modules/$f"; exit 1; }
done
[ ! -e "$OUT" ] || { echo "$OUT already exists"; exit 1; }

# The image's own copy of every file the diffs change. New files (--- /dev/null) have none.
# d17fi/ is our copy of two FlashInfer CUDA sources, JIT-built under its own module name, so its
# originals come from flashinfer/data/ in the image.
FILES=$(for d in "${DIFFS[@]}"; do sed -n 's|^--- a/||p' "$RECIPE/$d"; done | sort -u)
PY=$(echo "$FILES" | grep -v '^d17fi/')
CU=$(echo "$FILES" | grep '^d17fi/' | sed 's|^d17fi/|flashinfer/data/|')
mkdir -p "$OUT"
docker run --rm --entrypoint tar "$IMG" -C "/$SITE" -cf - $PY $CU | tar -xf - -C "$OUT"
mkdir -p "$OUT/d17fi"
(cd "$OUT/flashinfer/data" && tar -cf - csrc include) | tar -xf - -C "$OUT/d17fi"
rm -rf "$OUT/flashinfer/data"

# The five diffs touch disjoint files, so the order does not matter.
for d in "${DIFFS[@]}"; do
  patch -d "$OUT" -p1 --no-backup-if-mismatch -s < "$RECIPE/$d"
done
for f in "${MODULES[@]}"; do
  mkdir -p "$OUT/$(dirname "$f")"
  cp "$RECIPE/modules/$f" "$OUT/$f"
done

n=$(find "$OUT" -type f | wc -l)
[ "$n" -eq 73 ] || { echo "expected 73 files in $OUT, got $n"; exit 1; }
(cd "$OUT" && sha256sum --quiet -c "$RECIPE/SHA256SUMS") || { echo "hash check failed"; exit 1; }
echo "built $n patched files in $OUT, all hashes match"
