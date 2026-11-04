#!/usr/bin/env bash
#
# Builds PetIGA's Poisson3D demo, unmodified, in two arms into build/.
#
#   ./build.sh
#
# The fact is the one PetIGA states, in its own header (petiga.h; see
# annotations/petiga.patch):
#
#   IGAComputeSystem(IGA iga, Mat A, Vec B) __attribute__((tessera_guarantees("SPD(A)")));
#
# and the rule is PETSc's (SPD(A) at KSPSetOperators -> MAT_SPD + KSPCG; see
# annotations/petsc.patch). The demo's source is compiled from $PETIGA_DIR
# as it is, in both arms:
#
#   rcbase   the fact defined away with -D'tessera_guarantees(x)=': GMRES + ILU
#   tessera  as is:                                                  CG + ICC
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

SRC="$PETIGA_DIR/demo/Poisson3D.c"
require "PETSc" "$PETSC_DIR/$PETSC_ARCH/lib/libpetsc.so"
require "PetIGA" "$PETIGA_DIR/$PETSC_ARCH/lib"
require "reactant-clang" "${RC[0]}"
grep -qE 'IGAComputeSystem\(.*\) __attribute__\(\(tessera_guarantees\("SPD\(A\)"\)\)\)' \
  "$PETIGA_DIR/include/petiga.h" || { echo "petiga.h does not state the fact; apply annotations/petiga.patch" >&2; exit 1; }
CFLAGS=(-O2 -march=native)
INC=("-I$PETIGA_DIR/include" "-I$PETSC_DIR/include" "-I$PETSC_DIR/$PETSC_ARCH/include" $(mpicc -showme:compile))
LIBS=("-L$PETIGA_DIR/$PETSC_ARCH/lib" -lpetiga "-Wl,-rpath,$PETIGA_DIR/$PETSC_ARCH/lib"
      "-L$PETSC_DIR/$PETSC_ARCH/lib" -lpetsc "-Wl,-rpath,$PETSC_DIR/$PETSC_ARCH/lib" $(mpicc -showme:link) -lm)

echo "== build ($SRC, PETSc $(git -C "$PETSC_DIR" describe --tags --always), PetIGA $(git -C "$PETIGA_DIR" rev-parse --short HEAD)) =="
mkdir -p build
declare -A DEFS=([rcbase]="-Dtessera_guarantees(x)=" [tessera]="")
for arm in rcbase tessera; do
  "${RC[@]}" -fno-exceptions "${CFLAGS[@]}" "${INC[@]}" ${DEFS[$arm]} -c "$SRC" -o "build/poisson3d_$arm.o" \
    > "build/poisson3d_$arm.log" 2>&1 || { tail -20 "build/poisson3d_$arm.log" >&2; exit 1; }
  mpicc "build/poisson3d_$arm.o" "${LIBS[@]}" -o "build/poisson3d_$arm"
  echo "  built build/poisson3d_$arm"
done

echo
echo "== solver each arm uses (expected: rcbase gmres ilu, tessera cg icc) =="
for arm in rcbase tessera; do
  printf '  %-8s %s\n' "$arm" "$(OMP_NUM_THREADS=1 "build/poisson3d_$arm" -iga_elements 8 -ksp_view 2>/dev/null |
                                 awk '/^  type:/{printf "%s ", $2; if (++k == 2) exit}')"
done
