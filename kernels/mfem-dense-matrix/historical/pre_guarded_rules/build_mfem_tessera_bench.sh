#!/usr/bin/env bash
#
# Build one MFEM benchmark in one arm.
#
#   ./build_mfem_tessera_bench.sh <benchmark.cpp> [g++|rcbase|annotated]
#
#   g++        stock g++, no Reactant           -> <stem>_gpp
#   rcbase     reactant-clang, annotations off  -> <stem>_rcbase
#   annotated  reactant-clang, annotations on   -> <stem>_annotated
#
# rcbase is the control: it holds the compiler fixed so the annotation defines
# are the only difference, which is what licenses attributing a speedup to the
# rewrite. g++ is the independent reference -- it is what caught a 3.4x codegen
# deficit that BOTH reactant-clang arms shared and neither could have revealed.
# Quote rcbase-vs-annotated; report g++ alongside to show rcbase is not slow.
#
# Structured to match ../mpfr/build_mpfr_tessera_bench.sh. Rationale for the
# non-obvious flags and for MFEM-vs-MPFR differences lives in README.txt.
#
# Env overrides: MFEM_DIR OPENBLAS_DIR BENCH_DIR REACTANT_ROOT REACTANT_PLUGIN
#                COMPILE_TIMEOUT EMIT_IR
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <benchmark.cpp> [gxx|rcbase|annotated]" >&2
  exit 1
fi

BENCH_SRC="$1"
[[ -f "$BENCH_SRC" ]] || { echo "Benchmark source not found: $BENCH_SRC" >&2; exit 1; }
BENCH_SRC="$(readlink -f "$BENCH_SRC")"
STEM="$(basename "${BENCH_SRC%.*}")"

MODE="${2:-annotated}"
# Both spellings accepted, and normalized here before anything downstream tests
# MODE. The usage text above said 'gxx' while this case arm took only 'g++',
# so the documented spelling exited with an error. The MPFR script had the same
# split with the opposite and worse outcome -- there the unmatched spelling fell
# through to the reactant-clang branch and silently built a second rcbase.
case "$MODE" in
  g++|gxx)   MODE="g++"; TAG="gpp" ;;  # tag, not the mode name, so filenames stay '+'-free
  rcbase)    TAG="rcbase"    ;;
  annotated) TAG="annotated" ;;
  *) echo "Mode must be g++ (or gxx), rcbase or annotated" >&2; exit 1 ;;
esac

MFEM_DIR="${MFEM_DIR:-/home/jessicacotturone21/mfem}"
OPENBLAS_DIR="${OPENBLAS_DIR:-/home/jessicacotturone21/opt/openblas}"
BENCH_DIR="${BENCH_DIR:-/home/jessicacotturone21/Tessera-Benchmarks}"
REACTANT_ROOT="${REACTANT_ROOT:-/home/jessicacotturone21/Reactant}"

REACTANT_BIN="$REACTANT_ROOT/enzyme/bazel-bin"
REACTANT_CLANG="$REACTANT_BIN/reactant-clang"
REACTANT_PLUGIN="${REACTANT_PLUGIN:-$REACTANT_BIN/libClangReactant-24.so}"
REACTANT_RESOURCE_DIR="$REACTANT_BIN/reactant-clang-resource"
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-900}"

# Fail early and by name rather than partway through a long compile.
require() { [[ -e "$2" ]] || { echo "$1 not found: $2" >&2; exit 1; }; }
require "MFEM source dir" "$MFEM_DIR"
require "libmfem.a"       "$MFEM_DIR/libmfem.a"
require "OpenBLAS libdir" "$OPENBLAS_DIR/lib"
if [[ "$MODE" != "g++" ]]; then
  require "reactant-clang"        "$REACTANT_CLANG"
  require "Reactant plugin"       "$REACTANT_PLUGIN"
  require "Reactant resource dir" "$REACTANT_RESOURCE_DIR"
fi

# reactant-clang needs -fno-exceptions (the raising passes reject llvm.invoke),
# so the library must have been built without exceptions too or the mismatch
# surfaces much later as a link or runtime failure.
CONFIG_MK="$MFEM_DIR/config/config.mk"
if [[ -f "$CONFIG_MK" ]] && grep -qE '^MFEM_USE_EXCEPTIONS *= *YES' "$CONFIG_MK"; then
  echo "MFEM was configured with MFEM_USE_EXCEPTIONS=YES; rebuild with NO." >&2
  exit 1
fi

BENCH_OBJ="$BENCH_DIR/${STEM}_${TAG}.o"
BENCH_EXE="$BENCH_DIR/${STEM}_${TAG}"
BUILD_LOG="$BENCH_DIR/${STEM}_${TAG}.log"

# Compiled with the SAME compiler and defines as the benchmark, on purpose:
# tessera_wrappers.cpp #undefs the annotation macros itself, so building it this
# way exercises that guarantee instead of relying on the build to withhold a flag.
WRAPPER_SRC="$(dirname "$BENCH_SRC")/tessera_wrappers.cpp"
WRAPPER_OBJ="$BENCH_DIR/tessera_wrappers_${TAG}.o"
require "wrappers source" "$WRAPPER_SRC"

# Only the annotated arm gets these. Both are needed: the first exposes the
# tessera_op attributes on MFEM's declarations, the second exposes this repo's
# replacement ops and the #pragma optimize rules. With only one there is nothing
# to rewrite onto.
ANNOT_DEFINES=(-DMFEM_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS)

# -march=native is shared by ALL arms and must stay that way -- putting it in one
# arm would reintroduce the codegen confound rcbase exists to remove. It is here
# because reactant-clang does not vectorize small dense loops at its default
# -target-cpu x86-64 where g++ and clang++ 18 do; see README.txt for the numbers.
COMMON_FLAGS=(-O2 -std=c++17 -march=native "-I$MFEM_DIR")

REACTANT_FLAGS=(
  "-resource-dir=$REACTANT_RESOURCE_DIR"
  "-fplugin=$REACTANT_PLUGIN"
  -fno-exceptions
  -mllvm -reactant-backend=cpu
)

echo "mode=$MODE  src=$BENCH_SRC"
echo "exe=$BENCH_EXE  log=$BUILD_LOG"

# DEBUG_REACTANT=1 reports which sites the rules matched; the log is thousands of
# lines of loop chatter, so only a filtered tail reaches the terminal.
if [[ "$MODE" == "g++" ]]; then
  g++ "${COMMON_FLAGS[@]}" -c "$BENCH_SRC"   -o "$BENCH_OBJ"   2>&1 | tee    "$BUILD_LOG"
  g++ "${COMMON_FLAGS[@]}" -c "$WRAPPER_SRC" -o "$WRAPPER_OBJ" 2>&1 | tee -a "$BUILD_LOG"
else
  DEFINES=()
  [[ "$MODE" == "annotated" ]] && DEFINES=("${ANNOT_DEFINES[@]}")

  rc_compile() {  # $1=src $2=obj $3=redirect-op
    set +e
    if [[ "$3" == ">" ]]; then
      DEBUG_REACTANT=1 timeout "$COMPILE_TIMEOUT" "$REACTANT_CLANG" \
        "${REACTANT_FLAGS[@]}" "${COMMON_FLAGS[@]}" ${DEFINES[@]+"${DEFINES[@]}"} \
        -c "$1" -o "$2" > "$BUILD_LOG" 2>&1
    else
      DEBUG_REACTANT=1 timeout "$COMPILE_TIMEOUT" "$REACTANT_CLANG" \
        "${REACTANT_FLAGS[@]}" "${COMMON_FLAGS[@]}" ${DEFINES[@]+"${DEFINES[@]}"} \
        -c "$1" -o "$2" >> "$BUILD_LOG" 2>&1
    fi
    local rc=$?
    set -e
    if [[ $rc -ne 0 ]]; then
      echo "--- $(basename "$1") failed; last 40 filtered lines ---" >&2
      grep -vE "found loop with|^ " "$BUILD_LOG" | tail -40 >&2
      [[ $rc -eq 124 ]] && echo "compile timed out after ${COMPILE_TIMEOUT}s" >&2
      exit $rc
    fi
  }

  rc_compile "$BENCH_SRC"   "$BENCH_OBJ"   ">"
  grep -vE "found loop with|^ " "$BUILD_LOG" | tail -15
  rc_compile "$WRAPPER_SRC" "$WRAPPER_OBJ" ">>"

  # A readable .ll for checking what the rewrite produced -- in particular that
  # no unrewritten calls remain and the replacement's own fallback was not
  # rewritten into a self-call. Match exact mangled names, not substrings.
  if [[ "${EMIT_IR:-0}" == "1" ]]; then
    DEBUG_REACTANT=1 timeout "$COMPILE_TIMEOUT" "$REACTANT_CLANG" \
      "${REACTANT_FLAGS[@]}" "${COMMON_FLAGS[@]}" ${DEFINES[@]+"${DEFINES[@]}"} \
      -S -emit-llvm "$BENCH_SRC" -o "${BENCH_OBJ%.o}.ll" >/dev/null 2>&1 || true
    echo "IR: ${BENCH_OBJ%.o}.ll"
  fi
fi

# Linked with g++ in every arm: reactant-clang emits an ordinary ELF object and
# g++ gets the libstdc++ startup and search paths right. -rpath is not optional;
# OpenBLAS is outside the loader's default path and without it the binary builds
# clean then fails at exec. OpenBLAS supplies both BLAS and LAPACK.
g++ "$BENCH_OBJ" "$WRAPPER_OBJ" \
  -L"$MFEM_DIR" -lmfem \
  -L"$OPENBLAS_DIR/lib" -lopenblas -Wl,-rpath,"$OPENBLAS_DIR/lib" \
  -lrt -lm -o "$BENCH_EXE"

if ldd "$BENCH_EXE" | grep -q "not found"; then
  echo "warning: unresolved shared libraries:" >&2
  ldd "$BENCH_EXE" | grep "not found" >&2
fi

echo "Built $BENCH_EXE"
