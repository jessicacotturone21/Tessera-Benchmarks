#!/usr/bin/env bash
#
# Builds bench_sgemm.c in two arms, into build_sgemm/:
#
#   bench_sgemm_base  reactant-clang without the Tessera pipeline
#                    (DISABLE_REACTANT=1): OpenBLAS on the CPU
#   bench_sgemm       the Tessera pipeline with tessera_gpu.h's rules: cuBLAS
#                    when a GPU is available, OpenBLAS otherwise
#
# tessera_gpu.c (the cuBLAS wrappers, the copy functions and the _bytes
# functions) is compiled with gcc, which ignores the Tessera annotations, and
# linked into both. Fails if the Tessera arm does not call cuBLAS with copies
# around it.
#
#   ./build_sgemm.sh && build_sgemm/bench_sgemm_base && build_sgemm/bench_sgemm
#
# If GPU 0 is broken, run with CUDA_VISIBLE_DEVICES=1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"
cd "$HERE"

require "scipy-openblas32" "$SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so" \
  "run setup_scipy_openblas.sh at the top of the repository, or set SCIPY_OPENBLAS_DIR"
require "cuBLAS" "$CUDA_HOME/lib64/libcublas.so"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
FLAGS=(-O2 -std=gnu11 -I. -I"$SCIPY_OPENBLAS_DIR/include")
LIBS=(-L"$CUDA_HOME/lib64" -lcusolver -lcublas -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"
      -L"$SCIPY_OPENBLAS_DIR/lib" -lscipy_openblas
      -Wl,-rpath,"$SCIPY_OPENBLAS_DIR/lib" -lm)

mkdir -p build_sgemm
gcc -O2 -std=gnu11 -Wall -Wno-attributes -Wno-unknown-pragmas -I. \
  -I"$CUDA_HOME/include" -I"$SCIPY_OPENBLAS_DIR/include" \
  -c tessera_gpu.c -o build_sgemm/tessera_gpu.o

DISABLE_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" bench_sgemm.c build_sgemm/tessera_gpu.o \
  -o build_sgemm/bench_sgemm_base "${LIBS[@]}"
echo "  built build_sgemm/bench_sgemm_base"

tessera_replay build_sgemm/bench_sgemm bench_sgemm.c "${FLAGS[@]}" -- -O2
grep -q tessera-gpu-offloading build_sgemm/bench_sgemm.pipeline.txt || {
  echo "reactant-clang's pipeline has no tessera-gpu-offloading; add it to" \
    "raise.cpp and rebuild reactant-clang" >&2
  exit 1
}
DISABLE_REACTANT=1 "${RC[@]}" build_sgemm/bench_sgemm.o build_sgemm/tessera_gpu.o \
  -o build_sgemm/bench_sgemm "${LIBS[@]}"
echo "  built build_sgemm/bench_sgemm"

# The calls the Tessera arm makes after the passes, from build_sgemm/bench_sgemm.final.mlir.
count() { grep -c "llvm.call @$1(" build_sgemm/bench_sgemm.final.mlir || true; }
for fn in tessera_has_gpu tessera_cublas_sgemm tessera_cublas_sgemm_bytes \
  tessera_to_device tessera_from_device tessera_free_device scipy_cblas_sgemm; do
  printf '  %-28s %s\n' "$fn" "$(count "$fn")"
done
for fn in tessera_cublas_sgemm tessera_to_device tessera_from_device \
  tessera_free_device; do
  (($(count "$fn") > 0)) || {
    echo "bench_sgemm makes no call to $fn; see build_sgemm/bench_sgemm.final.mlir" >&2
    exit 1
  }
done
