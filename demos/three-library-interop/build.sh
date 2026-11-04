#!/usr/bin/env bash
#
# Three libraries' rules in one program (see src/interop_bench.c):
#
#   PETSc   petscksp.h  if SPD(A), KSPSetOperators -> + MAT_SPD, KSPCG
#                       fact: src/lib.h, assemble_laplacian guarantees SPD(A)
#   LAPACK  lapacke.h   if SPD(a), LAPACKE_dgesv -> LAPACKE_dposv
#                       fact: src/lib.h, form_gram_matrix guarantees SPD
#   MPFR    mpfr.h      if constant(n) && power_of_two(n),
#                       mpfr_mul_ui(rop, x, n) -> mpfr_mul_2ui(rop, x, log2(n))
#                       fact: the literal multipliers 4, 8, 16
#
#   ./build.sh     -> build/interop_{rcbase,tessera}
#
# Arms, both interop_bench.c through reactant-clang with -DMPFR_USE_NO_MACRO:
#   rcbase   no annotations on
#   tessera  -DLIB_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS
#            -DMPFR_ENABLE_TESSERA_ANNOTATIONS (PETSc's rule is always on
#            and needs only the fact)
# lib.c is built once with mpicc and linked into both.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "PETSc" "$PETSC_DIR/$PETSC_ARCH/lib/libpetsc.so"
require "libmpfr.a" "$MPFR_DIR/src/.libs/libmpfr.a"
require "reactant-clang" "${RC[0]}"
INC=(-Isrc "-I$PETSC_DIR/include" "-I$PETSC_DIR/$PETSC_ARCH/include" "-I$OPENBLAS_DIR/include" "-I$MPFR_DIR/src"
     $(mpicc -showme:compile))
LIBS=("-L$PETSC_DIR/$PETSC_ARCH/lib" -lpetsc "-Wl,-rpath,$PETSC_DIR/$PETSC_ARCH/lib"
      "-L$OPENBLAS_DIR/lib" -lopenblas "-Wl,-rpath,$OPENBLAS_DIR/lib" "$MPFR_DIR/src/.libs/libmpfr.a" -lgmp -lm)
declare -A DEFS=([rcbase]="-DMPFR_USE_NO_MACRO"
                 [tessera]="-DMPFR_USE_NO_MACRO -DLIB_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS -DMPFR_ENABLE_TESSERA_ANNOTATIONS")

echo "== build =="
mkdir -p build
# gcc does not know the Tessera attributes, and need not: lib.c only defines
# the functions, the attributes act where they are called.
mpicc -O2 -march=native -Wno-attributes "${INC[@]}" -c src/lib.c -o build/lib.o
# A compile that runs away fails instead of taking the machine with it (see
# applications/sollya-interval-mul/build.sh).
ulimit -v $((32 * 1024 * 1024))
for arm in rcbase tessera; do
  "${RC[@]}" -fno-exceptions -O2 -march=native "${INC[@]}" ${DEFS[$arm]} -c src/interop_bench.c -o "build/interop_$arm.o" \
    > "build/interop_$arm.log" 2>&1 || { tail -20 "build/interop_$arm.log" >&2; exit 1; }
  mpicc "build/interop_$arm.o" build/lib.o "${LIBS[@]}" -o "build/interop_$arm"
  printf '  %-8s calls: %s\n' "$arm" "$(objdump -dr "build/interop_$arm.o" |
    grep -oE 'R_X86_64_PLT32\s+(KSPSetType|MatSetOption|LAPACKE_d(gesv|posv)|mpfr_(mul|div)_(ui|2ui))\b' |
    awk '{print $2}' | sort | uniq -c | xargs)"
done
