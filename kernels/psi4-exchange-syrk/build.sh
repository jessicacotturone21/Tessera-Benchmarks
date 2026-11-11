#!/usr/bin/env bash
#
# Builds the arms of src/psi4_kbuild.c, a reproduction of Psi4's exchange
# build (DFHelper::compute_K), into build/:
#
#   gxx      gcc, as written
#   rcbase   reactant-clang and the Tessera passes, no annotations (the control)
#   tessera  the same with src/psi4_tessera.h's annotations and rule (-DPSI4_TESSERA):
#            C_DGEMM(A, A^T) becomes tl_gemm_aat, which calls dsyrk
#   manual   the same pipeline, dsyrk called by hand (-DMANUAL)
#
# The Tessera arms go through tessera_replay (env.sh). Prints, per arm, the
# calls compute_K makes after the passes: tl_gemm_aat in the tessera arm only.
# OPENBLAS_LIB=scipy_openblas builds against a scipy-openblas wheel's library,
# whose symbols are prefixed.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "OpenBLAS" "$OPENBLAS_DIR/lib"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
OPENBLAS_LIB="${OPENBLAS_LIB:-openblas}"
BLASDEF=(); [[ $OPENBLAS_LIB == scipy_openblas ]] && BLASDEF=(-DOPENBLAS_SCIPY_PREFIX)
FLAGS=(-O2 -march=native -std=gnu11 -Isrc "${BLASDEF[@]}")
LIBS=(build/c_dgemm.o -L"$OPENBLAS_DIR/lib" -l"$OPENBLAS_LIB" -Wl,-rpath,"$OPENBLAS_DIR/lib" -lm)

mkdir -p build
gcc "${FLAGS[@]}" -c src/c_dgemm.c -o build/c_dgemm.o
gcc "${FLAGS[@]}" src/psi4_kbuild.c -o build/kbuild_gxx "${LIBS[@]}"
echo "  built build/kbuild_gxx"
declare -A DEFS=([rcbase]="" [tessera]="-DPSI4_TESSERA" [manual]="-DMANUAL")
for arm in rcbase tessera manual; do
  tessera_replay "build/kbuild_$arm" src/psi4_kbuild.c "${FLAGS[@]}" ${DEFS[$arm]} -- -O2 -march=native
  gcc "build/kbuild_$arm.o" -o "build/kbuild_$arm" "${LIBS[@]}"
  calls=$(awk '/llvm.func.*@compute_K\(/{p=1} p{print} p&&/^  }/{exit}' "build/kbuild_$arm.final.mlir" |
          grep -o 'llvm.call [a-z ]*@[A-Za-z_0-9]*' | sed 's/llvm.call [a-z ]*@//' | sort | uniq -c | xargs)
  printf '  built build/kbuild_%-8s compute_K calls: %s\n' "$arm" "$calls"
done
grep -q 'llvm.call @tl_gemm_aat' build/kbuild_tessera.final.mlir || { echo "the rule did not fire" >&2; exit 1; }
! grep -q 'llvm.call @tl_gemm_aat' build/kbuild_rcbase.final.mlir || { echo "rcbase calls the helper" >&2; exit 1; }
