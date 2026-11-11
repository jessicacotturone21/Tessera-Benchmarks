#!/usr/bin/env bash
#
# Builds four AMG drivers into build/, from setup.sh's tree, which differ only
# in parcsr_ls/par_cycle.c (the V-cycle, which calls the smoother):
#
#   gxx      the tree's own par_cycle object (gcc)
#   rcbase   par_cycle.c through reactant-clang and the Tessera passes,
#            src/hypre_tessera.h injected but off (the control)
#   tessera  the same with -DHYPRE_TESSERA: the cycle's single l1-Jacobi sweeps
#            go to a helper that, when u is all zeros, sets u = w D^{-1} f
#            without the matrix-vector product
#   manual   par_cycle.c with src/par_cycle.manual.patch (the same shortcut,
#            on the first sweep only), gcc
#
# Each arm gets a copy of libparcsr_ls.a with its par_cycle object; the tree is
# not modified.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
T=$AMG_DIR
require "AMG build (run setup.sh)" "$T/test/amg.o"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
FLAGS=(-I"$T/parcsr_ls" -I"$T" -I"$T/utilities" -I"$T/krylov" -I"$T/seq_mv" -I"$T/parcsr_mv" -I"$T/IJ_mv"
       -O2 -DHYPRE_SEQUENTIAL=1)
LIBS=(-L"$T/parcsr_mv" -L"$T/IJ_mv" -L"$T/seq_mv" -L"$T/krylov" -L"$T/utilities"
      -lparcsr_mv -lseq_mv -lIJ_mv -lkrylov -lHYPRE_utilities -lm)
mkdir -p build
link() {  # link <arm> <par_cycle object>
  mkdir -p "build/lib-$1"
  cp "$T/parcsr_ls/libparcsr_ls.a" "build/lib-$1/"
  cp "$2" "build/lib-$1/par_cycle.o"
  (cd "build/lib-$1" && ar r libparcsr_ls.a par_cycle.o)
  gcc -o "build/amg_$1" "$T/test/amg.o" -L"build/lib-$1" -lparcsr_ls "${LIBS[@]}"
  echo "  built build/amg_$1"
}
(cd build && ar x "$T/parcsr_ls/libparcsr_ls.a" par_cycle.o && mv par_cycle.o par_cycle_gxx.o)
link gxx build/par_cycle_gxx.o
for arm in rcbase tessera; do
  defs=(); [[ $arm == tessera ]] && defs=(-DHYPRE_TESSERA)
  tessera_replay "build/par_cycle_$arm" "$T/parcsr_ls/par_cycle.c" "${FLAGS[@]}" \
    -include "$HERE/src/hypre_tessera.h" "${defs[@]}" -- -O2
  link $arm "build/par_cycle_$arm.o"
done
cp "$T/parcsr_ls/par_cycle.c" build/par_cycle.manual.c
(cd build && patch -s par_cycle.manual.c < "$HERE/src/par_cycle.manual.patch")
gcc "${FLAGS[@]}" -c build/par_cycle.manual.c -o build/par_cycle_manual.o
link manual build/par_cycle_manual.o
for arm in rcbase tessera; do
  echo "  $arm: smoother calls sent to the helper: $(grep -c 'llvm.call @tl_relax_zero_guess' "build/par_cycle_$arm.final.mlir" || true)"
done
grep -q 'llvm.call @tl_relax_zero_guess' build/par_cycle_tessera.final.mlir || { echo "the rule did not fire" >&2; exit 1; }
