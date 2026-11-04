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
MLIR_TRANSLATE="${MLIR_TRANSLATE:-/usr/lib/llvm-18/bin/mlir-translate}"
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

# --- running -----------------------------------------------------------------
# The core single-threaded runs are pinned to.
CPU="${CPU:-8}"

# reactant-clang as every benchmark invokes it. Scripts add -fno-exceptions
# where the original measurements had it.
RC=("$REACTANT_BIN/reactant-clang" "-resource-dir=$REACTANT_BIN/reactant-clang-resource"
    "-fplugin=$REACTANT_BIN/libClangReactant-24.so" -mllvm -reactant-backend=cpu)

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
