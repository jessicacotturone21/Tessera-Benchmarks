#!/usr/bin/env bash
#
# Builds four versions of OpenCV's geometry library, which holds the
# Levenberg-Marquardt solver (modules/geometry/src/levmarq.cpp), and links the
# test programs against each, into build/:
#
#   gxx      OpenCV as setup.sh built it (g++)
#   rcbase   levmarq.cpp through reactant-clang and the Tessera passes,
#            src/opencv_tessera.h injected but off (the control)
#   tessera  the same with -DOPENCV_TESSERA: every cv::solve(..., DECOMP_SVD)
#            in the file goes to tl_solve_spd_first (Cholesky if the matrix is
#            symmetric and Cholesky succeeds, else the original solve)
#   manual   levmarq.cpp with src/levmarq.manual.patch, compiled as ninja does
#
# Each version is OpenCV's own link command for libopencv_geometry with only
# the levmarq object replaced; the other libraries are setup.sh's.
#   ./build.sh  ->  build/lib-<arm>/, build/lm_<arm>, build/micro_<arm>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
require "OpenCV build (run setup.sh)" "$OPENCV_BUILD/build.ninja"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
OBJ=modules/geometry/CMakeFiles/opencv_geometry.dir/src/levmarq.cpp.o
LIB=$(cd "$OPENCV_BUILD/lib" && ls libopencv_geometry.so.*.*.* | head -1)
COMPILE=$(ninja -C "$OPENCV_BUILD" -t commands "$OBJ" | tail -1)
LINK=$(ninja -C "$OPENCV_BUILD" -t commands "lib/$LIB" | tail -1)
# ninja's compile command, as flags for reactant-clang: no compiler, ccache,
# dependency-file options, -o or -c.
mapfile -t FLAGS < <(python3 - "$COMPILE" <<'PY'
import shlex, sys
args = shlex.split(sys.argv[1]); out = []; skip = False
for a in args[1:]:
    if skip: skip = False; continue
    if a in ('-o', '-c', '-MT', '-MF'): skip = True; continue
    if a in ('-MD', '-MMD') or a.endswith('c++') or a.endswith('ccache'): continue
    out.append(a)
print('\n'.join(out))
PY
)
mkdir -p build
relink() {  # relink <arm> <object>: libopencv_geometry with <object> for levmarq's
  local arm=$1 obj=$2 cmd
  mkdir -p "build/lib-$arm"
  cp -a "$OPENCV_BUILD"/lib/*.so* "build/lib-$arm/"
  cmd=${LINK//$OBJ/$obj}
  cmd=${cmd//"-o lib/$LIB"/"-o $HERE/build/lib-$arm/$LIB"}
  (cd "$OPENCV_BUILD" && bash -c "$cmd") > "build/link-$arm.log" 2>&1 || { tail -20 "build/link-$arm.log" >&2; exit 1; }
}
SRC="$OPENCV_SRC/modules/geometry/src/levmarq.cpp"
mkdir -p build/lib-gxx && cp -a "$OPENCV_BUILD"/lib/*.so* build/lib-gxx/
for arm in rcbase tessera; do
  defs=(); [[ $arm == tessera ]] && defs=(-DOPENCV_TESSERA)
  tessera_replay "build/levmarq_$arm" "$SRC" "${FLAGS[@]}" -include "$HERE/src/opencv_tessera.h" "${defs[@]}" \
    -- -O3 -msse3 -fPIC
  relink $arm "$HERE/build/levmarq_$arm.o"
done
cp "$SRC" build/levmarq.manual.cpp
(cd build && patch -s levmarq.manual.cpp < "$HERE/src/levmarq.manual.patch")
cmd=${COMPILE//"$OBJ"/$HERE/build/levmarq_manual.o}
# ninja names the source by whatever path CMake was given (which may reach
# OPENCV_SRC through a symlink), so match the path's tail, not "$SRC".
cmd=$(sed "s#[^ ]*/modules/geometry/src/levmarq\.cpp#$HERE/build/levmarq.manual.cpp#" <<< "$cmd")
grep -q "$HERE/build/levmarq.manual.cpp" <<< "$cmd" || { echo "levmarq.cpp not found in ninja's compile command" >&2; exit 1; }
# The copy lives in build/, so its quote includes need the original's directory.
(cd "$OPENCV_BUILD" && bash -c "$cmd -iquote $OPENCV_SRC/modules/geometry/src")
relink manual "$HERE/build/levmarq_manual.o"
INC=(); for m in core calib geometry features flann imgproc video; do INC+=(-I"$OPENCV_SRC/modules/$m/include"); done
for arm in gxx rcbase tessera manual; do
  for t in lm micro; do
    g++ -O2 -std=c++17 "${INC[@]}" -I"$OPENCV_BUILD" "src/$t.cpp" -o "build/${t}_$arm" -L"build/lib-$arm" \
      -Wl,-rpath,"$HERE/build/lib-$arm" -lopencv_core -lopencv_geometry
  done
done
helper=$(grep -c 'llvm.call @_ZL18tl_solve_spd_first' build/levmarq_tessera.final.mlir || true)
base=$(grep -c 'llvm.call @_ZL18tl_solve_spd_first' build/levmarq_rcbase.final.mlir || true)
echo "  calls to tl_solve_spd_first in levmarq.cpp: tessera $helper, rcbase $base"
[[ $helper -gt 0 && $base -eq 0 ]] || { echo "the rule did not fire as expected" >&2; exit 1; }
