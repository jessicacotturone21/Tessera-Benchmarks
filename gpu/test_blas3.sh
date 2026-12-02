#!/usr/bin/env bash
# Builds and runs test_blas3.c with a plain compiler (no Tessera passes): the
# level-3 cuBLAS wrappers and their _bytes functions against OpenBLAS.
#
#   ./test_blas3.sh              run the test
#   ./test_blas3.sh --sanitize   run it under compute-sanitizer, which also
#                                catches a _bytes too small for what cuBLAS reads
#
# If a GPU isn't working, run with CUDA_VISIBLE_DEVICES=1 ./test_blas3.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"
cd "$HERE"

require "scipy-openblas32" "$SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so" \
  "run setup_scipy_openblas.sh at the top of the repository, or set SCIPY_OPENBLAS_DIR"
require "cuBLAS" "$CUDA_HOME/lib64/libcublas.so"

mkdir -p build
# gcc does not know the Tessera annotations and rules in tessera_gpu.h.
gcc -O2 -std=gnu11 -Wall -Wno-attributes -Wno-unknown-pragmas -I. \
  -I"$CUDA_HOME/include" -I"$SCIPY_OPENBLAS_DIR/include" \
  test_blas3.c tessera_gpu.c -o build/test_blas3 \
  -L"$CUDA_HOME/lib64" -lcusolver -lcublas -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" \
  -L"$SCIPY_OPENBLAS_DIR/lib" -lscipy_openblas \
  -Wl,-rpath,"$SCIPY_OPENBLAS_DIR/lib" -lm

if [[ ${1:-} == --sanitize ]]; then
  "$CUDA_HOME/bin/compute-sanitizer" --error-exitcode 1 ./build/test_blas3
else
  ./build/test_blas3
fi
