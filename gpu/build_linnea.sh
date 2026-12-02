#!/usr/bin/env bash
#
# Builds bench_linnea.c, kernels/openblas-linnea's five programs (ols, gls,
# opt, tri, diag: only dgemm, dgemv and dgesv, as a non-expert writes them), in
# three arms, into build_linnea/:
#
#   bench_base        reactant-clang without the Tessera pipeline
#                     (DISABLE_REACTANT=1): OpenBLAS on the CPU
#   bench_gpu         the pipeline with tessera_gpu.h's rules alone
#                     (-DTESSERA_NO_LINNEA_RULES): every call as written, on
#                     cuBLAS and cuSOLVER
#   bench_linnea_gpu  the pipeline with Linnea's rules too
#                     (tessera_linnea_gpu.h): the stated facts pick the
#                     specialized routine, and that runs on cuBLAS or cuSOLVER
#
# bench_linnea_gpu with no GPU visible (CUDA_VISIBLE_DEVICES=) takes the
# fallback of every GPU rule: Linnea's rewrites on OpenBLAS alone, as in
# kernels/openblas-linnea. run_linnea.sh times it as a fourth arm.
#
# bench_linnea.c is kernels/openblas-linnea/src/bench.c with its #include
# changed; the build fails if it differs in anything else. Prints the calls
# each program makes in each arm and fails if they are not the expected ones.
#
#   ./build_linnea.sh && ./run_linnea.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"
cd "$HERE"

require "scipy-openblas32" "$SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so" \
  "run setup_scipy_openblas.sh at the top of the repository, or set SCIPY_OPENBLAS_DIR"
require "cuBLAS" "$CUDA_HOME/lib64/libcublas.so"
require "cuSOLVER" "$CUDA_HOME/lib64/libcusolver.so"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
same_but ../kernels/openblas-linnea/src/bench.c bench_linnea.c '#include "tessera_'

FLAGS=(-O2 -std=gnu11 -I. -I"$SCIPY_OPENBLAS_DIR/include")
LIBS=(-L"$CUDA_HOME/lib64" -lcusolver -lcublas -lcudart -Wl,-rpath,"$CUDA_HOME/lib64"
      -L"$SCIPY_OPENBLAS_DIR/lib" -lscipy_openblas
      -Wl,-rpath,"$SCIPY_OPENBLAS_DIR/lib" -lm)
OUT=build_linnea

mkdir -p $OUT
gcc -O2 -std=gnu11 -Wall -Wno-attributes -Wno-unknown-pragmas -I. \
  -I"$CUDA_HOME/include" -I"$SCIPY_OPENBLAS_DIR/include" \
  -c tessera_gpu.c -o $OUT/tessera_gpu.o

DISABLE_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" bench_linnea.c $OUT/tessera_gpu.o \
  -o $OUT/bench_base "${LIBS[@]}"
echo "  built $OUT/bench_base"

declare -A DEFS=([gpu]="-DTESSERA_NO_LINNEA_RULES" [linnea_gpu]="")
for arm in gpu linnea_gpu; do
  tessera_replay $OUT/bench_$arm bench_linnea.c "${FLAGS[@]}" ${DEFS[$arm]} -- -O2
  DISABLE_REACTANT=1 "${RC[@]}" $OUT/bench_$arm.o $OUT/tessera_gpu.o \
    -o $OUT/bench_$arm "${LIBS[@]}"
  echo "  built $OUT/bench_$arm"
done

# The library calls function $2 makes in the binary $OUT/bench_$1 (after
# LLVM), without the copies and checks around the GPU calls.
calls() {
  objdump -d --no-show-raw-insn "$OUT/bench_$1" |
    awk -v f="<$2>:" '$2 == f {p=1; next} p && /^$/ {p=0} p' |
    grep -o 'call.*<[^>]*>' |
    sed 's/.*<//; s/>//; s/@plt//; s/^scipy_//; s/^LAPACKE_//; s/^cblas_//; s/^tessera_//' |
    { grep -vE '^(__tessera_fact_|has_gpu$|is_profitable$|to_device$|from_device$|free_device$|memcpy$)|_bytes$' || true; } |
    sort | uniq -c | awk '{printf "%s%s", sep, $2 ($1 > 1 ? "x" $1 : ""); sep=" "}'
}
for arm in base gpu linnea_gpu; do
  for p in ols gls opt tri diag; do
    printf '  %-10s %-5s %s\n' "$arm" "$p" "$(calls $arm $p)"
  done
done

# The expected calls. Each GPU call keeps its CPU fallback for when no GPU is
# available, so the GPU arms list both. In linnea_gpu, Linnea's rewrite comes
# first and the GPU rule takes the routine it chose: dgesv becomes dposv or
# dtrtrs on cuSOLVER, dgemm dsyrk or dtrmm on cuBLAS. dlacpy, tl_symmetrize and
# tl_dgmm have no GPU version; tl_diagsv is inlined into diag, which then has
# no library call left.
expect() {
  local got; got=$(calls "$1" "$2")
  [[ $got == "$3" ]] || { echo "bench_$1 $2: calls '$got', expected '$3'" >&2; exit 1; }
}
expect base       ols  "dgemm dgemv dgesv"
expect gpu        ols  "cublas_dgemm cublas_dgemv cusolver_dgesv dgemm dgemv dgesv"
expect gpu        gls  "cublas_dgemm cublas_dgemv cusolver_dgesvx2 dgemm dgemv dgesvx2"
expect gpu        opt  "cublas_dgemmx2 cublas_dgemv cusolver_dgesv dgemmx2 dgemv dgesv"
expect gpu        tri  "cublas_dgemm cusolver_dgesv dgemm dgesv"
expect gpu        diag "cusolver_dgesv dgesv"
expect linnea_gpu ols  "cublas_dgemv cublas_dsyrk cusolver_dposv dgemv dposv dsyrk tl_symmetrize"
expect linnea_gpu gls  "cublas_dgemm cublas_dgemv cusolver_dposvx2 dgemm dgemv dposvx2"
expect linnea_gpu opt  "cublas_dgemm cublas_dgemv cusolver_dposv dgemm dgemv dposv tl_dgmm"
expect linnea_gpu tri  "cublas_dtrmm cusolver_dtrtrs dlacpy dtrmm dtrtrs"
expect linnea_gpu diag ""
echo "  rewrites as expected"
