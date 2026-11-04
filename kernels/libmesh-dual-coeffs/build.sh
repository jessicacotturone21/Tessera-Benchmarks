#!/usr/bin/env bash
#
# Builds the arms of the libMesh dual-coefficient benchmark into build/.
#
#   ./build.sh
#
#   gxx        g++, src/dual_coeffs_kernel.C (lu_solve)              -> build/dual_coeffs_bench_gxx
#   rcbase     reactant-clang, the same source (lu_solve)            -> build/dual_coeffs_bench_rcbase
#   annotated  reactant-clang, src/dual_coeffs_kernel.tessera.C (the
#              SPD fact) and -DLIBMESH_ENABLE_TESSERA_ANNOTATIONS (the
#              rule in libMesh's dense_matrix.h)                     -> build/dual_coeffs_bench_annotated
#   manual     reactant-clang, src/dual_coeffs_kernel.manual.C: the hand
#              rewrite of f8c35d3ec4, i.e. fe_base.C today            -> build/dual_coeffs_bench_manual
#
# rcbase is the control: same compiler and flags as annotated. Quote rcbase vs
# annotated. gxx shows rcbase is not slow; manual is what a person did by
# hand, and annotated should match it.
#
# Only the kernel differs between arms. The driver is built once with g++, and
# every arm links the same libmesh_opt.so ($LIBMESH_INSTALL, g++, stock but for
# the annotations in dense_matrix.h -- annotations/libmesh.patch -- which are
# off without the define). The rewrite changes which libMesh function the
# kernel calls, not libMesh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "libMesh install" "$LIBMESH_INSTALL/bin/libmesh-config"
require "reactant-clang" "${RC[0]}"
# The installed dense_matrix.h must be the annotated one from the source tree.
cmp -s "$LIBMESH_SRC/include/numerics/dense_matrix.h" "$LIBMESH_INSTALL/include/libmesh/dense_matrix.h" \
  || cp "$LIBMESH_SRC/include/numerics/dense_matrix.h" "$LIBMESH_INSTALL/include/libmesh/dense_matrix.h"
same_but src/dual_coeffs_kernel.C src/dual_coeffs_kernel.tessera.C 'tessera_guarantees'
same_but src/dual_coeffs_kernel.C src/dual_coeffs_kernel.manual.C '_solve\(Dcol, coeffcol\)'

LMC="$LIBMESH_INSTALL/bin/libmesh-config"
# Shared by every arm, so codegen flags cannot differ between them.
CXXFLAGS=(-O2 -std=c++17 -march=native $("$LMC" --cppflags) $("$LMC" --include))
LIBS=($("$LMC" --libs))
mkdir -p build

echo "== driver (g++, shared by all arms) =="
g++ "${CXXFLAGS[@]}" -c src/dual_coeffs_bench.C -o build/dual_coeffs_bench.o

echo "== gxx =="
g++ "${CXXFLAGS[@]}" -c src/dual_coeffs_kernel.C -o build/kernel_gxx.o

declare -A SRC=([rcbase]=src/dual_coeffs_kernel.C [annotated]=src/dual_coeffs_kernel.tessera.C
                [manual]=src/dual_coeffs_kernel.manual.C)
for arm in rcbase annotated manual; do
  echo "== $arm =="
  defs=()
  [[ $arm == annotated ]] && defs=(-DLIBMESH_ENABLE_TESSERA_ANNOTATIONS)
  DEBUG_REACTANT=1 "${RC[@]}" -fno-exceptions "${CXXFLAGS[@]}" ${defs[@]+"${defs[@]}"} \
    -c "${SRC[$arm]}" -o "build/kernel_$arm.o" > "build/kernel_$arm.log" 2>&1
  DEBUG_REACTANT=1 "${RC[@]}" -fno-exceptions "${CXXFLAGS[@]}" ${defs[@]+"${defs[@]}"} \
    -S -emit-llvm "${SRC[$arm]}" -o "build/kernel_$arm.ll" >> "build/kernel_$arm.log" 2>&1
  { grep -E "warning:|error:" "build/kernel_$arm.log" | grep -v "different data layouts" || true; } | sed 's/^/  /'
done

for arm in gxx rcbase annotated manual; do
  g++ build/dual_coeffs_bench.o "build/kernel_$arm.o" "${LIBS[@]}" -o "build/dual_coeffs_bench_$arm"
done

echo
echo "== did the rewrite fire? =="
# Counted on the calls in each arm's IR, by exact mangled name.
LU='call void @_ZN7libMesh11DenseMatrixIdE8lu_solveERKNS_11DenseVectorIdEERS3_('
CH='call void @_ZN7libMesh11DenseMatrixIdE14cholesky_solveIdEEvRKNS_11DenseVectorIT_EERS5_('
for arm in rcbase annotated manual; do
  printf '  %-9s lu_solve %s, cholesky_solve %s, fact markers left %s\n' "$arm" \
    "$(grep -cF "$LU" "build/kernel_$arm.ll" || true)" \
    "$(grep -cF "$CH" "build/kernel_$arm.ll" || true)" \
    "$(grep -c '__tessera_fact' "build/kernel_$arm.ll" || true)"
done
echo "  expected: rcbase 1/0, annotated 0/1, manual 0/1; no markers left"
echo "  and what each object calls:"
for arm in gxx rcbase annotated manual; do
  printf '  %-9s %s\n' "$arm" "$(nm -uC "build/kernel_$arm.o" | grep -oE 'DenseMatrix<double>::(lu_solve|cholesky_solve<double>)' | sort -u | tr '\n' ' ')"
done
