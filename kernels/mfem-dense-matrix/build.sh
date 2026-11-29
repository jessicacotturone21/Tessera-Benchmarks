#!/usr/bin/env bash
#
# Builds the MFEM small-dense-matrix experiments into build/.
#
#   ./build.sh
#
# With Tessera (gxx, rcbase, annotated arms):
#   mfem_defgrad_kernel   ExaConstit's deformation-gradient loop, standalone,
#                         under the guarded rules in tessera_mfem_dense_rules.hpp
#   fallback_test         both sides of every guarded rule (annotated only; run
#                         here, under a timeout)
# Without Tessera (g++ only; each decides whether a rewrite is worth writing):
#   mfem_invert_gate      CalcInverse vs DenseMatrix::Invert() at 3x3
#   mfem_invert_tiers     stack LUFactors vs Invert() for n = 4..
#   mfem_kernel_headroom  what is left after the Invert rewrite
#   mfem_spd_factor       Cholesky vs LU (DenseMatrixInverse's spd flag)
#   mfem_rap_fusion       NEGATIVE: MFEM's RAP is not a fused kernel
#
# The MFEM functions the rules match are annotated in MFEM's own
# linalg/densemat.hpp and linalg/kernels.hpp (annotations/mfem.patch), gated on
# MFEM_ENABLE_TESSERA_ANNOTATIONS. MFEM is $MFEM_LAPACK_DIR
# (MFEM_USE_LAPACK=YES; headers from $MFEM_DIR, see env.sh), OpenBLAS supplies
# BLAS and LAPACK.
#
# rcbase is the control: it holds the compiler fixed so the annotation defines
# are the only difference. gxx is the independent reference -- it is what
# caught a 3.4x codegen deficit that both reactant-clang arms shared before
# -march=native was added to every arm. Quote rcbase vs annotated.
#
# historical/ holds two experiments this does not build: they need rules that
# are no longer in the header (see the README).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "libmfem.a" "$MFEM_LAPACK_DIR/libmfem.a"
MFEM_INC=("-I$MFEM_DIR" "-DMFEM_CONFIG_FILE=\"$MFEM_LAPACK_DIR/config/_config.hpp\"")
require "OpenBLAS" "$OPENBLAS_DIR/lib"
require "reactant-clang" "${RC[0]}"
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-900}"
ANNOT_DEFINES=(-DMFEM_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS)
LINK=(-L"$MFEM_LAPACK_DIR" -lmfem -L"$OPENBLAS_DIR/lib" -lopenblas -Wl,-rpath,"$OPENBLAS_DIR/lib" -lrt -lm)
mkdir -p build

# build <name> <arm>: src/<name>.cpp -> build/<name>_<arm>
build() {
  local name=$1 arm=$2 obj="build/$1_$2.o" log="build/$1_$2.log"
  # -march=native in every Tessera-experiment arm, so codegen flags cannot
  # differ between them; reactant-clang does not vectorize small dense loops
  # at its default target.
  local flags=(-O2 -std=c++17 -march=native "${MFEM_INC[@]}" -Isrc)
  if [[ $arm == gxx ]]; then
    g++ "${flags[@]}" -c "src/$name.cpp" -o "$obj" > "$log" 2>&1 || { tail -20 "$log" >&2; exit 1; }
  else
    local defs=(); [[ $arm == annotated ]] && defs=("${ANNOT_DEFINES[@]}")
    local rc=0
    DEBUG_REACTANT=1 timeout "$COMPILE_TIMEOUT" "${RC[@]}" "${flags[@]}" ${defs[@]+"${defs[@]}"} \
      -c "src/$name.cpp" -o "$obj" > "$log" 2>&1 || rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "--- $name ($arm) failed; last 40 filtered lines of $log ---" >&2
      grep -vE "found loop with|^ " "$log" | tail -40 >&2
      exit $rc
    fi
    # A rule that does not parse, an annotation the plugin drops, or a guard
    # whose check cannot be built leave the program unrewritten and correct.
    grep -E "warning:" "$log" | grep -v "different data layouts" | sort -u | tail -5 || true
  fi
  g++ "$obj" "${LINK[@]}" -o "build/$1_$2"
  echo "  built build/$1_$2"
}

# The gate experiments were measured as documented in each file: plain
# g++ -O2, no -march=native.
build_plain() {
  g++ -O2 -std=c++17 "${MFEM_INC[@]}" "src/$1.cpp" "${LINK[@]}" -o "build/$1_gxx"
  echo "  built build/$1_gxx"
}

echo "== with Tessera =="
for arm in gxx rcbase annotated; do build mfem_defgrad_kernel "$arm"; done
build fallback_test annotated
echo "== without Tessera =="
build mfem_kernel_headroom gxx
for name in mfem_invert_gate mfem_invert_tiers mfem_spd_factor mfem_rap_fusion; do build_plain "$name"; done

echo
echo "== fallback_test (every branch of every guard, against a reference) =="
timeout 120 build/fallback_test_annotated | tail -5
