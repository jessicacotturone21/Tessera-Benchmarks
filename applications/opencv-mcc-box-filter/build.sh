#!/usr/bin/env bash
#
# Builds OpenCV's objdetect library five ways, with only the Wiener filter's
# object (modules/objdetect/src/mcc/wiener_filter.cpp) replaced, and links the
# MCC benchmark against each, into build/:
#
#   gxx      OpenCV as setup.sh built it (g++)
#   rcbase   wiener_filter.cpp through reactant-clang and the Tessera passes,
#            src/opencv_filter_tessera.h injected but off (the control)
#   tessera  the same with -DOPENCV_FILTER_TESSERA: every cv::filter2D in the
#            file goes to tl_filter2d_structured, which looks at the kernel on
#            every call
#   memo     the same with -DOPENCV_FILTER_TESSERA_MEMO: the helper reuses the
#            analysis of a kernel whose bytes it has seen
#   manual   wiener_filter.cpp with src/wiener_filter.manual.patch (boxFilter
#            written in), compiled as ninja does
#
# Then src/frames.cpp (a loop filtering many frames with one kernel) through
# reactant-clang for rcbase, tessera, memo and split (-DOPENCV_FILTER_TESSERA_SPLIT,
# with tessera-hoist-invariant added to the pipeline), and with g++; and
# src/check_cost.cpp with g++.
#   ./build.sh  ->  build/lib-<arm>/, build/mcc_<arm>, build/frames_<arm>, build/check_cost
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
require "OpenCV build (run setup.sh)" "$OPENCV_BUILD/build.ninja"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
OBJ=modules/objdetect/CMakeFiles/opencv_objdetect.dir/src/mcc/wiener_filter.cpp.o
LIB=$(cd "$OPENCV_BUILD/lib" && ls libopencv_objdetect.so.*.*.* | head -1)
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
# tessera_replay with tessera-hoist-invariant after tessera-apply-pdl: the pass
# is in enzymexlamlir-opt but not in reactant-clang's own pipeline.
tessera_replay_hoist() {
  local out=$1 src=$2 compile=() object=()
  shift 2
  while (($#)) && [[ $1 != -- ]]; do compile+=("$1"); shift; done
  (($#)) && shift
  object=("$@")
  [[ $out == /* ]] || out=$PWD/$out
  DEBUG_REACTANT=1 DEBUG_REACTANT_IMPORTED_MLIR_MOD_PATH="$out.imported.mlir" DISABLE_REACTANT=0 \
    "${RC[@]}" "${compile[@]}" -S -emit-llvm "$src" -o "$out.reactant.ll" > "$out.debug.log" 2>&1 ||
    { tail -20 "$out.debug.log" >&2; return 1; }
  sed -n 's/^ passes to run: //p' "$out.debug.log" |
    sed 's/tessera-apply-pdl,/tessera-apply-pdl,tessera-hoist-invariant,/' > "$out.pipeline.txt"
  grep -q tessera-hoist-invariant "$out.pipeline.txt" || { echo "no tessera-apply-pdl in the pipeline" >&2; return 1; }
  "$ENZYMEXLA_OPT" "$out.imported.mlir" --pass-pipeline="builtin.module($(cat "$out.pipeline.txt"))" \
    -o "$out.final.mlir" 2> "$out.final.err" || { tail -20 "$out.final.err" >&2; return 1; }
  "$MLIR_TRANSLATE" --mlir-to-llvmir "$out.final.mlir" -o "$out.ll" || return 1
  { grep -m1 '^target datalayout' "$out.reactant.ll"; grep -m1 '^target triple' "$out.reactant.ll"
    grep -v '^target datalayout\|^target triple' "$out.ll"; } > "$out.fixed.ll"
  DISABLE_REACTANT=1 "${RC[@]}" "${object[@]}" -c "$out.fixed.ll" -o "$out.o" > "$out.object.log" 2>&1 ||
    { tail -20 "$out.object.log" >&2; return 1; }
}
mkdir -p build
relink() {  # relink <arm> <object>: libopencv_objdetect with <object> for wiener_filter's
  local arm=$1 obj=$2 cmd
  mkdir -p "build/lib-$arm"
  cp -a "$OPENCV_BUILD"/lib/*.so* "build/lib-$arm/"
  cmd=${LINK//$OBJ/$obj}
  cmd=${cmd//"-o lib/$LIB"/"-o $HERE/build/lib-$arm/$LIB"}
  (cd "$OPENCV_BUILD" && bash -c "$cmd") > "build/link-$arm.log" 2>&1 || { tail -20 "build/link-$arm.log" >&2; exit 1; }
}
SRC="$OPENCV_SRC/modules/objdetect/src/mcc/wiener_filter.cpp"
H="$HERE/src/opencv_filter_tessera.h"
mkdir -p build/lib-gxx && cp -a "$OPENCV_BUILD"/lib/*.so* build/lib-gxx/
declare -A DEF=([rcbase]="" [tessera]=-DOPENCV_FILTER_TESSERA [memo]=-DOPENCV_FILTER_TESSERA_MEMO
                [split]=-DOPENCV_FILTER_TESSERA_SPLIT)
for arm in rcbase tessera memo; do
  tessera_replay "build/wiener_$arm" "$SRC" "${FLAGS[@]}" -include "$H" ${DEF[$arm]} -- -O3 -msse3 -fPIC
  relink $arm "$HERE/build/wiener_$arm.o"
done
cp "$SRC" build/wiener_filter.manual.cpp
(cd build && patch -s wiener_filter.manual.cpp < "$HERE/src/wiener_filter.manual.patch")
cmd=${COMPILE//"$OBJ"/$HERE/build/wiener_manual.o}
# ninja names the source by whatever path CMake was given (which may reach
# OPENCV_SRC through a symlink), so match the path's tail, not "$SRC".
cmd=$(sed "s#[^ ]*/modules/objdetect/src/mcc/wiener_filter\.cpp#$HERE/build/wiener_filter.manual.cpp#" <<< "$cmd")
grep -q "$HERE/build/wiener_filter.manual.cpp" <<< "$cmd" || { echo "wiener_filter.cpp not found in ninja's compile command" >&2; exit 1; }
# The copy lives in build/, so its quote includes need the original's directory.
(cd "$OPENCV_BUILD" && bash -c "$cmd -iquote $OPENCV_SRC/modules/objdetect/src/mcc")
relink manual "$HERE/build/wiener_manual.o"
INC=(); for m in core imgproc objdetect features flann geometry calib; do INC+=(-I"$OPENCV_SRC/modules/$m/include"); done
for arm in gxx rcbase tessera memo manual; do
  g++ -O2 -std=c++17 "${INC[@]}" -I"$OPENCV_BUILD" src/mcc_bench.cpp -o "build/mcc_$arm" -L"build/lib-$arm" \
    -Wl,-rpath,"$HERE/build/lib-$arm" -lopencv_core -lopencv_imgproc -lopencv_objdetect
done
# The frames loop, and the check's own cost.
CVLIBS=(-L"$OPENCV_BUILD/lib" -Wl,-rpath,"$OPENCV_BUILD/lib" -lopencv_core -lopencv_imgproc)
FINC=(-O2 -std=c++17 -I"$OPENCV_SRC/modules/core/include" -I"$OPENCV_SRC/modules/imgproc/include" -I"$OPENCV_BUILD")
g++ "${FINC[@]}" src/frames.cpp -o build/frames_gxx "${CVLIBS[@]}"
for arm in rcbase tessera memo split; do
  replay=tessera_replay; [[ $arm == split ]] && replay=tessera_replay_hoist
  $replay "build/frames_$arm" "$HERE/src/frames.cpp" "${FINC[@]}" -include "$H" ${DEF[$arm]} -- -O2
  g++ "build/frames_$arm.o" -o "build/frames_$arm" "${CVLIBS[@]}"
done
g++ "${FINC[@]}" -Wno-attributes -Wno-unknown-pragmas -include "$H" -DOPENCV_FILTER_TESSERA_MEMO \
  src/check_cost.cpp -o build/check_cost "${CVLIBS[@]}"
# Evidence: which filter calls each build makes, in the final IR.
count() { grep -o "llvm.call @[A-Za-z0-9_]*\(filter2D\|filter2d_[a-z]*\|kernel_analyze\)[A-Za-z0-9_]*" "$1" | sed 's/llvm.call @//' | sort | uniq -c | sed 's/^/    /'; }
{
  for arm in rcbase tessera memo; do echo "  wiener_filter.cpp, $arm:"; count build/wiener_$arm.final.mlir; done
  for arm in rcbase tessera memo split; do echo "  frames.cpp, $arm:"; count build/frames_$arm.final.mlir; done
  # Whether tessera-hoist-invariant moved the analysis out of the frame loop:
  # the loop's body is the block with the call to tl_filter2d_with.
  echo "  frames.cpp, split: tl_kernel_analyze in the same block as tl_filter2d_with (= not hoisted):"
  awk '/^  \^bb|^  llvm.func/ {blk=$0} /tl_kernel_analyze/ && !/addressof|llvm.func/ {a=blk} /llvm.call @_ZL16tl_filter2d_with/ {w=blk} END {print "    " (a==w ? "yes, not hoisted" : "no, hoisted")}' build/frames_split.final.mlir
} | tee build/rewrites.txt
grep -q tl_filter2d_structured build/wiener_tessera.final.mlir && grep -q tl_filter2d_structured build/wiener_memo.final.mlir &&
  ! grep -q tl_filter2d build/wiener_rcbase.final.mlir || { echo "the rule did not fire as expected" >&2; exit 1; }
