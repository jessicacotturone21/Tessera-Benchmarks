# Where the toolchain and the libraries the benchmarks build against live.
#
# Sourced by every build.sh and run.sh; nothing here is benchmark-specific.
# Every variable can be overridden from the environment, so on another machine
# set the ones that differ (or edit the defaults below) and leave the scripts
# alone.
#
# Several of the library trees below carry the Tessera annotations as local
# edits; annotations/ has each one as a patch against upstream.

ROOT="${ROOT:-/mnt2/jessicacotturone21}"

# --- compilers ---------------------------------------------------------------
# reactant-clang and its plugin, from a Reactant checkout whose
# enzyme/workspace.bzl points OVERRIDE_ENZYMEXLA_PATH at an Enzyme-JaX with the
# tessera passes.
REACTANT_BIN="${REACTANT_BIN:-$ROOT/Reactant/enzyme/bazel-bin}"
# The MLIR tools, for the benchmarks written directly as tessera MLIR.
ENZYMEXLA_OPT="${ENZYMEXLA_OPT:-$ROOT/Enzyme-JaX/bazel-bin/enzymexlamlir-opt}"
# mlir-translate from the LLVM Enzyme-JaX pins, so that it reads what
# enzymexlamlir-opt writes; in Enzyme-JaX:
#   bazel build @llvm-project//mlir:mlir-translate
MLIR_TRANSLATE="${MLIR_TRANSLATE:-$ROOT/Enzyme-JaX/bazel-bin/external/llvm-project/mlir/mlir-translate}"
FILECHECK="${FILECHECK:-$ROOT/llvm-project/build/bin/FileCheck}"

# --- libraries ---------------------------------------------------------------
OPENBLAS_DIR="${OPENBLAS_DIR:-$ROOT/opt/openblas}"
# PETSc 3.25.6, branch tessera-annotations: the SPD rule is in its headers.
PETSC_DIR="${PETSC_DIR:-$ROOT/petsc}"
PETSC_ARCH="${PETSC_ARCH:-arch-tessera-opt}"
PETIGA_DIR="${PETIGA_DIR:-$ROOT/PetIGA}"
# MFEM, annotated headers, three builds: serial with LAPACK and -march=native
# (the default), the same without -march=native, and MPI (for the miniapps).
MFEM_DIR="${MFEM_DIR:-$ROOT/mfem}"
MFEM_NOARCH_DIR="${MFEM_NOARCH_DIR:-$ROOT/mfem-noarch}"
MFEM_MPI_DIR="${MFEM_MPI_DIR:-$ROOT/mfem-mpi}"
MPFR_DIR="${MPFR_DIR:-$ROOT/mpfr}"
MPFI_DIR="${MPFI_DIR:-$ROOT/mpfi}"
FPLLL_DIR="${FPLLL_DIR:-$ROOT/fplll}"
SOLLYA_DIR="${SOLLYA_DIR:-$ROOT/sollya}"
GAWK_DIR="${GAWK_DIR:-$ROOT/gawk}"
LIBMESH_SRC="${LIBMESH_SRC:-$ROOT/libmesh}"
# libMesh as installed from LIBMESH_SRC (g++ build); not in git.
LIBMESH_INSTALL="${LIBMESH_INSTALL:-$ROOT/tessera-bench-deps/libmesh-install}"
# ExaConstit and its dependencies, built by its install scripts; its MFEM's
# headers are annotated.
EXA_BUILDS="${EXA_BUILDS:-$ROOT/exaconstit/exaconstit_builds}"
# Built by the setup.sh of the benchmark that uses each, at a pinned commit:
# OpenCV 5.x (kernels/opencv-levmarq-cholesky), ImageMagick 6 with the sparse
# convolution variant (applications/imagemagick-emboss-sparse), and LLNL's AMG
# proxy app, sequential (applications/hypre-amg-zero-guess).
OPENCV_SRC="${OPENCV_SRC:-$ROOT/opencv}"
OPENCV_BUILD="${OPENCV_BUILD:-$ROOT/opencv-build}"
IMAGEMAGICK6_DIR="${IMAGEMAGICK6_DIR:-$ROOT/ImageMagick6}"
AMG_DIR="${AMG_DIR:-$ROOT/AMG}"

# --- running -----------------------------------------------------------------
# The core single-threaded runs are pinned to.
CPU="${CPU:-8}"

# One timing protocol for every run.sh: RUNS runs of each arm, the arms
# interleaved within each run (so a change in machine load hits them alike),
# every raw time kept in the results file, and the median reported with the
# min and max. Each run waits until the 1-minute load average is below
# MAX_LOAD: the machine is shared.
RUNS="${RUNS:-5}"
MAX_LOAD="${MAX_LOAD:-8}"
tessera_wait_quiet() {
  while awk -v m="$MAX_LOAD" '{exit !($1 >= m)}' /proc/loadavg; do sleep 30; done
}
# "median [min, max]" of the numbers on stdin (whitespace-separated); "-" if none.
tessera_median() {
  tr -s ' \t' '\n\n' | grep -E '^[-+0-9.eE]+$' | sort -g |
    awk '{a[NR] = $1} END {
      if (NR == 0) { print "-"; exit }
      m = NR % 2 ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2
      printf "%.4g [%.4g, %.4g]\n", m, a[1], a[NR] }'
}
# The first lines of every results file: the versions and the protocol.
tessera_header() {
  tessera_stamp
  echo "# protocol: $RUNS runs per arm, arms interleaved, median [min, max]; each run waits for load < $MAX_LOAD"
}

# reactant-clang as every benchmark invokes it. Scripts add -fno-exceptions
# where the original measurements had it.
# Set REACTANT_PLUGIN= (empty) for a reactant-clang with the plugin built in.
REACTANT_PLUGIN="${REACTANT_PLUGIN-$REACTANT_BIN/libClangReactant-24.so}"
RC=("$REACTANT_BIN/reactant-clang" "-resource-dir=$REACTANT_BIN/reactant-clang-resource"
    ${REACTANT_PLUGIN:+"-fplugin=$REACTANT_PLUGIN"} -mllvm -reactant-backend=cpu)

# The versions a measurement was made with, as '#' lines for the top of a
# results file: the benchmark repository, the toolchain (commits, and when each
# binary was built), every library checkout that exists, and the machine and
# its load. "+N modified" counts tracked files with local edits, such as the
# annotations in the library trees (annotations/ has them as patches).
#   tessera_stamp >> "$RES"
TESSERA_BENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tessera_stamp() {
  local name dir n
  _tessera_rev() {
    git -C "$2" rev-parse --git-dir > /dev/null 2>&1 || return 0
    n=$(git -C "$2" status --short --untracked-files=no 2>/dev/null | wc -l)
    printf '#   %-20s %s %s%s\n' "$1" "$(git -C "$2" rev-parse --short=12 HEAD)" \
      "$(git -C "$2" branch --show-current 2>/dev/null)" "$( ((n)) && echo " +$n modified")"
  }
  echo "# measured: $(date '+%Y-%m-%d %H:%M:%S %Z') on $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) threads"
  echo "# load: $(cut -d' ' -f1-3 /proc/loadavg); single-thread runs pinned to CPU $CPU"
  echo "# repositories:"
  _tessera_rev Tessera-Benchmarks "$TESSERA_BENCH_ROOT"
  for name in Enzyme-JaX Reactant petsc PetIGA mfem mpfr mpfi fplll sollya gawk libmesh \
              ExaConstit exaconstit-mfem opencv ImageMagick6 AMG graphviz jburkardt-c; do
    dir=$ROOT/$name
    case $name in
      opencv) dir=$OPENCV_SRC ;; ImageMagick6) dir=$IMAGEMAGICK6_DIR ;; AMG) dir=$AMG_DIR ;;
      petsc) dir=$PETSC_DIR ;; PetIGA) dir=$PETIGA_DIR ;; mfem) dir=$MFEM_DIR ;; mpfr) dir=$MPFR_DIR ;;
      mpfi) dir=$MPFI_DIR ;; fplll) dir=$FPLLL_DIR ;; sollya) dir=$SOLLYA_DIR ;; gawk) dir=$GAWK_DIR ;;
      libmesh) dir=$LIBMESH_SRC ;; ExaConstit) dir=$EXA_BUILDS/ExaConstit ;; exaconstit-mfem) dir=$EXA_BUILDS/mfem ;;
    esac
    [[ -d $dir ]] && _tessera_rev "$name" "$dir"
  done
  echo "# binaries built:"
  for name in "${RC[0]}" "$REACTANT_PLUGIN" "$ENZYMEXLA_OPT" "$MLIR_TRANSLATE"; do
    [[ -n $name && -e $name ]] && printf '#   %-20s %s\n' "$(basename "$name")" "$(date -r "$name" '+%Y-%m-%d %H:%M')"
  done
  echo "# gcc $(gcc -dumpfullversion); $(clang-19 --version 2>/dev/null | head -1) (gawk, Sollya: shared files);" \
       "$(mpirun --version 2>/dev/null | head -1)"
}

# Fails early, by name, if a dependency is missing.
require() { [[ -e "$2" ]] || { echo "$1 not found: $2 (set it in env.sh)" >&2; exit 1; }; }

# Checks that two source arms differ only in lines matching a pattern, so a
# copy cannot drift from the file it was made from without the build saying so.
#   same_but <a> <b> <regex>
same_but() {
  local extra
  extra=$(diff "$1" "$2" | grep -E '^[<>]' | grep -vE "^[<>] .*($3)" || true)
  [[ -z $extra ]] || { echo "$1 and $2 differ in more than /$3/:" >&2; echo "$extra" >&2; exit 1; }
}

# Compiles one file the way demos/sorted-vector-lookup/dump_ir.sh replays it:
# reactant-clang imports it and reports its pass list, ENZYMEXLA_OPT runs that
# list on the imported module, MLIR_TRANSLATE turns the result into LLVM IR,
# and reactant-clang compiles that, without its own pipeline, into <out>.o.
# Keeps <out>.final.mlir (where a rewrite shows) and <out>.final.err (Tessera's
# remarks). Flags after `--` are for the last step only.
#   tessera_replay <out> <source> <compile flags...> -- <object flags...>
tessera_replay() {
  local out=$1 src=$2 compile=() object=()
  shift 2
  while (($#)) && [[ $1 != -- ]]; do compile+=("$1"); shift; done
  (($#)) && shift
  object=("$@")
  [[ $out == /* ]] || out=$PWD/$out
  DEBUG_REACTANT=1 DEBUG_REACTANT_IMPORTED_MLIR_MOD_PATH="$out.imported.mlir" DISABLE_REACTANT=0 \
    "${RC[@]}" "${compile[@]}" -S -emit-llvm "$src" -o "$out.reactant.ll" > "$out.debug.log" 2>&1 ||
    { tail -20 "$out.debug.log" >&2; return 1; }
  sed -n 's/^ passes to run: //p' "$out.debug.log" > "$out.pipeline.txt"
  "$ENZYMEXLA_OPT" "$out.imported.mlir" --pass-pipeline="builtin.module($(cat "$out.pipeline.txt"))" \
    -o "$out.final.mlir" 2> "$out.final.err" || { tail -20 "$out.final.err" >&2; return 1; }
  "$MLIR_TRANSLATE" --mlir-to-llvmir "$out.final.mlir" -o "$out.ll" || return 1
  { grep -m1 '^target datalayout' "$out.reactant.ll"; grep -m1 '^target triple' "$out.reactant.ll"
    grep -v '^target datalayout\|^target triple' "$out.ll"; } > "$out.fixed.ll"
  DISABLE_REACTANT=1 "${RC[@]}" "${object[@]}" -c "$out.fixed.ll" -o "$out.o" > "$out.object.log" 2>&1 ||
    { tail -20 "$out.object.log" >&2; return 1; }
}
