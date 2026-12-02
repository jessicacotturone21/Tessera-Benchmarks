#!/usr/bin/env bash
# Builds and runs test_gemm.c with a plain compiler (no Tessera passes).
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
  test_gemm.c tessera_gpu.c -o build/test_gemm \
  -L"$CUDA_HOME/lib64" -lcusolver -lcublas -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" \
  -L"$SCIPY_OPENBLAS_DIR/lib" -lscipy_openblas \
  -Wl,-rpath,"$SCIPY_OPENBLAS_DIR/lib" -lm
./build/test_gemm


# If a GPU isn't working, run with CUDA_VISIBLE_DEVICES=1 ./test_gemm.sh