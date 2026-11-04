#!/usr/bin/env bash
#
# Builds the source arms of PETSc's bench_kspsolve.c into build/.
#
#   ./build.sh
#
#   src/bench_kspsolve.manual.c    PETSc's file as it ships (3.25.6), which
#                                  marks its matrix SPD by hand: GMRES + ICC
#   src/bench_kspsolve.stripped.c  those hand-written MatSetOption lines
#                                  removed: GMRES + ILU
#   src/bench_kspsolve.tessera.c   stripped, plus one fact on FillCOO:
#                                  __attribute__((tessera_guarantees("SPD(A)")))
#                                  CG + ICC
#   src/bench_kspsolve.shipped_tessera.c
#                                  PETSc's file as it ships, plus the same
#                                  one fact, as a statement right after the
#                                  hand-written MatSetOption lines (a fact
#                                  stated before them is dropped, because
#                                  MatSetOption is not annotated read-only):
#                                  CG + ICC (nothing removed)
#   build/bench_manual_noplugin    the shipped file built with reactant-clang
#                                  WITHOUT the Tessera plugin: a control for
#                                  the pipeline itself (GMRES + ICC)
#
# The rule that turns the fact into MatSetOption(A, MAT_SPD, PETSC_TRUE) and
# KSPSetType(ksp, KSPCG) is in PETSc's own headers (petscksp.h, petscmat.h) on
# the tessera-annotations branch of $PETSC_DIR; see annotations/petsc.patch.
# All arms use the same compiler, flags and headers; manual_noplugin drops only the plugin.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "PETSc" "$PETSC_DIR/$PETSC_ARCH/lib/libpetsc.so"
require "reactant-clang" "${RC[0]}"
CFLAGS=(-O2 -march=native)
INC=("-I$PETSC_DIR/include" "-I$PETSC_DIR/$PETSC_ARCH/include" $(mpicc -showme:compile))
LIBS=("-L$PETSC_DIR/$PETSC_ARCH/lib" -lpetsc "-Wl,-rpath,$PETSC_DIR/$PETSC_ARCH/lib" $(mpicc -showme:link) -lm)

echo "== sources (PETSc headers from $PETSC_DIR, $(git -C "$PETSC_DIR" describe --tags --always)) =="
# The copies may differ only in the lines that make them different arms.
same_but src/bench_kspsolve.manual.c src/bench_kspsolve.stripped.c 'MAT_SPD|PETSC_HAVE_HIP|#endif'
same_but src/bench_kspsolve.stripped.c src/bench_kspsolve.tessera.c 'tessera_guarantees'
same_but src/bench_kspsolve.manual.c src/bench_kspsolve.shipped_tessera.c 'tessera_guarantees'
echo "  manual -> stripped:";  diff src/bench_kspsolve.manual.c src/bench_kspsolve.stripped.c | sed 's/^/    /' || true
echo "  stripped -> tessera:"; diff src/bench_kspsolve.stripped.c src/bench_kspsolve.tessera.c | sed 's/^/    /' || true

echo
echo "== build =="
mkdir -p build
for arm in stripped manual tessera shipped_tessera; do
  "${RC[@]}" -fno-exceptions "${CFLAGS[@]}" "${INC[@]}" -c "src/bench_kspsolve.$arm.c" -o "build/bench_$arm.o" \
    > "build/bench_$arm.log" 2>&1 || { tail -20 "build/bench_$arm.log" >&2; exit 1; }
  mpicc "build/bench_$arm.o" "${LIBS[@]}" -o "build/bench_$arm"
  echo "  built build/bench_$arm"
done
# Control: same compiler binary and flags, no plugin (unknown tessera attributes and the rule pragma are ignored).
"${RC[0]}" "${RC[1]}" -Wno-unknown-attributes -Wno-unknown-pragmas -fno-exceptions "${CFLAGS[@]}" "${INC[@]}" \
  -c src/bench_kspsolve.manual.c -o build/bench_manual_noplugin.o > build/bench_manual_noplugin.log 2>&1 \
  || { tail -20 build/bench_manual_noplugin.log >&2; exit 1; }
mpicc build/bench_manual_noplugin.o "${LIBS[@]}" -o build/bench_manual_noplugin
echo "  built build/bench_manual_noplugin"

echo
echo "== solver each arm uses (expected: stripped gmres ilu, manual gmres icc, tessera cg icc,"
echo "   shipped_tessera cg icc, manual_noplugin gmres icc) =="
for arm in stripped manual tessera shipped_tessera manual_noplugin; do
  printf '  %-16s %s\n' "$arm" \
    "$(OMP_NUM_THREADS=1 "build/bench_$arm" -n 8 -ksp_view 2>/dev/null |
       awk '/^  type:/{printf "%s ", $2; if (++k == 2) exit}')"
done
