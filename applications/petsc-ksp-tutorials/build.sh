#!/usr/bin/env bash
#
# Builds three source arms of each of PETSc's KSP tutorials ex2, ex54, ex55
# and ex56 into build/.
#
#   ./build.sh [example ...]       default: ex2 ex54 ex55 ex56
#
#   src/<ex>.manual.c    the tutorial as PETSc ships it. Each tells PETSc by
#                        hand what it knows of its matrix -- ex2 that it is
#                        symmetric (MAT_SYMMETRIC), ex54/55/56 that it is SPD
#                        (MAT_SPD, MAT_SPD_ETERNAL) -- so PETSc picks ICC:
#                        GMRES + ICC
#   src/<ex>.stripped.c  those MatSetOption lines removed: GMRES + ILU
#   src/<ex>.tessera.c   stripped, plus one statement saying the matrix is
#                        SPD once it will not change again before
#                        KSPSetOperators:
#                            __attribute__((tessera_guarantees("SPD(A)")));
#                        The rule in PETSc's petscksp.h does the rest: CG + ICC
#   src/<ex>.shipped_tessera.c
#                        the tutorial as PETSc ships it, plus the same one
#                        statement: CG + ICC (nothing removed). In ex2 it
#                        goes after the hand-written MatSetOption line: a
#                        fact stated before it is dropped, because
#                        MatSetOption is not annotated read-only.
#   build/<ex>_manual_noplugin
#                        the shipped file built with reactant-clang WITHOUT
#                        the Tessera plugin: a control for the pipeline
#                        itself (GMRES + ICC)
#
# The rule and the annotations it uses (on MatSetOption, KSPSetType,
# KSPSetOperators, MatMult, MatCreateVecs) are the same ones
# ../petsc-bench-kspsolve uses; none is specific to a tutorial. See
# annotations/petsc.patch.
#
# ex54/55/56 call KSPSetFromOptions before KSPSetOperators, so in them the
# rule's KSPSetType overrides a -ksp_type given on the command line.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

EXAMPLES=("$@")
[[ ${#EXAMPLES[@]} -gt 0 ]] || EXAMPLES=(ex2 ex54 ex55 ex56)
require "PETSc" "$PETSC_DIR/$PETSC_ARCH/lib/libpetsc.so"
require "reactant-clang" "${RC[0]}"
CFLAGS=(-O2 -march=native)
INC=("-I$PETSC_DIR/include" "-I$PETSC_DIR/$PETSC_ARCH/include" $(mpicc -showme:compile))
LIBS=("-L$PETSC_DIR/$PETSC_ARCH/lib" -lpetsc "-Wl,-rpath,$PETSC_DIR/$PETSC_ARCH/lib" $(mpicc -showme:link) -lm)

echo "== sources (PETSc headers from $PETSC_DIR, $(git -C "$PETSC_DIR" describe --tags --always)) =="
for ex in "${EXAMPLES[@]}"; do
  # The copies may differ only in the lines that make them different arms.
  same_but "src/$ex.manual.c" "src/$ex.stripped.c" 'MatSetOption\(.*(MAT_SYMMETRIC|MAT_SPD)|A is symmetric'
  same_but "src/$ex.stripped.c" "src/$ex.tessera.c" 'tessera_guarantees'
  same_but "src/$ex.manual.c" "src/$ex.shipped_tessera.c" 'tessera_guarantees'
  echo "  $ex, stripped -> tessera:"; diff "src/$ex.stripped.c" "src/$ex.tessera.c" | sed 's/^/    /' || true
done

echo
echo "== build =="
mkdir -p build
for ex in "${EXAMPLES[@]}"; do
  for arm in stripped manual tessera shipped_tessera; do
    "${RC[@]}" -fno-exceptions "${CFLAGS[@]}" "${INC[@]}" -c "src/$ex.$arm.c" -o "build/${ex}_$arm.o" \
      > "build/${ex}_$arm.log" 2>&1 || { tail -20 "build/${ex}_$arm.log" >&2; exit 1; }
    mpicc "build/${ex}_$arm.o" "${LIBS[@]}" -o "build/${ex}_$arm"
  done
  # Control: same compiler binary and flags, no plugin (unknown tessera attributes and the rule pragma are ignored).
  "${RC[0]}" "${RC[1]}" -Wno-unknown-attributes -Wno-unknown-pragmas -fno-exceptions "${CFLAGS[@]}" "${INC[@]}" \
    -c "src/$ex.manual.c" -o "build/${ex}_manual_noplugin.o" > "build/${ex}_manual_noplugin.log" 2>&1 \
    || { tail -20 "build/${ex}_manual_noplugin.log" >&2; exit 1; }
  mpicc "build/${ex}_manual_noplugin.o" "${LIBS[@]}" -o "build/${ex}_manual_noplugin"
  echo "  built build/${ex}_{stripped,manual,tessera,shipped_tessera,manual_noplugin}"
done

echo
echo "== solver each arm uses (expected: stripped gmres ilu, manual gmres icc, tessera cg icc) =="
for ex in "${EXAMPLES[@]}"; do
  for arm in stripped manual tessera shipped_tessera manual_noplugin; do
    printf '  %-5s %-16s %s\n' "$ex" "$arm" \
      "$(OMP_NUM_THREADS=1 "build/${ex}_$arm" -ksp_view 2>/dev/null |
         awk '/^  type:/{printf "%s ", $2; if (++k == 2) exit}')"
  done
done
