#!/usr/bin/env bash
#
# A guarantee in a library header, a rule in another library's header, and a
# program with no annotations of its own:
#
#   src/gram.h         form_gram_matrix guarantees SPD(G): G = V^T V + lambda I,
#                      lambda > 0
#   lapacke.h          if SPD(a), LAPACKE_dgesv (LU) -> LAPACKE_dposv (Cholesky)
#                      (OpenBLAS's header; annotations/openblas-lapacke.patch)
#   src/ridge_bench.c  form_gram_matrix(...); LAPACKE_dgesv(...G...)
#
#   ./build.sh         -> build/ridge_{rcbase,tessera,manual}
#
# Arms, all from ridge_bench.c, all through reactant-clang:
#   rcbase    no annotations: LU
#   tessera   -DTESSERA_ENABLE_ANNOTATIONS -DGRAM_ENABLE_TESSERA_ANNOTATIONS
#   manual    -DMANUAL_CHOLESKY: LAPACKE_dposv written by hand
#
# The gram library is built once with gcc and linked into every arm; OpenBLAS
# is stock apart from its annotated headers (the annotations are on
# declarations, so they act where the calling file is compiled).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "OpenBLAS" "$OPENBLAS_DIR/lib"
require "reactant-clang" "${RC[0]}"
grep -q 'lapack.gesv' "$OPENBLAS_DIR/include/lapacke.h" ||
  { echo "lapacke.h is not annotated; apply annotations/openblas-lapacke.patch" >&2; exit 1; }
INC=(-Isrc "-I$OPENBLAS_DIR/include")
LIBS=("-L$OPENBLAS_DIR/lib" -lopenblas "-Wl,-rpath,$OPENBLAS_DIR/lib" -lm)
declare -A DEFS=([rcbase]="" [tessera]="-DTESSERA_ENABLE_ANNOTATIONS -DGRAM_ENABLE_TESSERA_ANNOTATIONS"
                 [manual]="-DMANUAL_CHOLESKY")

echo "== build =="
mkdir -p build
gcc -O2 -march=native "${INC[@]}" -c src/gram.c -o build/gram.o
for arm in rcbase tessera manual; do
  "${RC[@]}" -fno-exceptions -O2 -march=native "${INC[@]}" ${DEFS[$arm]} -c src/ridge_bench.c -o "build/ridge_$arm.o" \
    > "build/ridge_$arm.log" 2>&1 || { tail -20 "build/ridge_$arm.log" >&2; exit 1; }
  gcc "build/ridge_$arm.o" build/gram.o "${LIBS[@]}" -o "build/ridge_$arm"
  printf '  %-8s calls: %s\n' "$arm" \
    "$(objdump -dr "build/ridge_$arm.o" | grep -oE 'LAPACKE_d(gesv|posv)' | sort | uniq -c | xargs)"
done
echo "  expected: rcbase dgesv, tessera and manual dposv"
