#!/usr/bin/env bash
#
# Build the arms of the ExaConstit deformation-gradient benchmark.
#
#   ./build.sh
#
#   gxx        mpicxx (g++), ExaConstit's models/mechanics_umat.cpp   -> build/exa_defgrad_bench_gxx
#   rcbase     reactant-clang, same source and flags                  -> build/exa_defgrad_bench_rcbase
#   annotated  reactant-clang, plus -DMFEM_ENABLE_TESSERA_ANNOTATIONS
#              -DTESSERA_ENABLE_ANNOTATIONS                           -> build/exa_defgrad_bench_annotated
#
# rcbase is the control: same compiler, source, flags and forced include as
# annotated; only the two defines differ. Quote rcbase vs annotated. gxx shows
# rcbase is not slow.
#
# ExaConstit's source is not edited. The rules come in through -include
# tessera_mfem_dense_rules.hpp, from ../mfem-dense-matrix/src (rules only; every right-hand side is an MFEM
# function); the annotations they match are
# on MFEM's declarations in ExaConstit's MFEM (install_cpu/include/mfem/linalg/
# densemat.hpp), gated on the define, so the library links unchanged.
#
# Only mechanics_umat.cpp differs between arms. The driver, the rest of
# ExaConstit (libexaconstit.a -- whose own mechanics_umat.o is not pulled in,
# since the arm's object defines the same symbols first) and the test UMAT
# library are built once with g++ and shared.
#
# Exceptions stay on: ExaConstit's TOML reader throws, and the raising pipeline
# now turns invokes into calls itself (invoke-to-call), so -fno-exceptions is
# neither possible here nor needed.
#
# Paths come from ../../env.sh (EXA_BUILDS, REACTANT_BIN).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

# The rules header, shared with ../mfem-dense-matrix.
RULES_DIR="$HERE/../mfem-dense-matrix/src"
EXA="$EXA_BUILDS/ExaConstit"

require "ExaConstit library"    "$EXA/build_cpu/lib/libexaconstit.a"
require "ExaConstit MFEM"       "$EXA_BUILDS/mfem/install_cpu/lib/libmfem.a"
require "rules header"          "$RULES_DIR/tessera_mfem_dense_rules.hpp"
require "reactant-clang"        "$REACTANT_BIN/reactant-clang"
require "Reactant plugin"       "$REACTANT_BIN/libClangReactant-24.so"
require "Reactant resource dir" "$REACTANT_BIN/reactant-clang-resource"
grep -q 'tessera_op("mfem.invert(this:val=inout)")' \
  "$EXA_BUILDS/mfem/install_cpu/include/mfem/linalg/densemat.hpp" \
  || { echo "ExaConstit's MFEM densemat.hpp is not annotated" >&2; exit 1; }

# ExaConstit's own include line (build_cpu/compile_commands.json), plus MPI,
# which mpicxx adds implicitly and reactant-clang needs spelled out, and the
# MFEM root that tessera_mfem_dense_rules.hpp's "linalg/densemat.hpp" resolves in.
INCLUDES=(-DHAVE_EXACONSTIT $(mpicxx -showme:compile)
  -I"$EXA/build_cpu/include" -I"$EXA/src"
  -isystem "$EXA_BUILDS/mfem/install_cpu/include"
  -isystem "$EXA_BUILDS/hypre/src/hypre_cpu/include"
  -isystem "$EXA_BUILDS/metis-5.1.0/install_cpu/include"
  -isystem "$EXA_BUILDS/ExaCMech/install_cpu/include/ecmech"
  -isystem "$EXA_BUILDS/RAJA/install_cpu/include"
  -isystem "$EXA_BUILDS/camp/install_cpu/include"
  -isystem "$EXA_BUILDS/ExaCMech/install_cpu/include/snls"
  -I"$EXA_BUILDS/mfem/install_cpu/include/mfem" -I"$RULES_DIR")
# ExaConstit builds Release as -O3 -DNDEBUG. -march=native is added for every
# arm: reactant-clang does not vectorize small dense loops at its default
# target (see ../mfem-dense-matrix/README.md), and it must not differ between arms.
FLAGS=(-O3 -DNDEBUG -std=c++17 -march=native -fPIC)
FORCE=(-include tessera_mfem_dense_rules.hpp)
ANNOT=(-DMFEM_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS)
LIBS=("$EXA/build_cpu/lib/libexaconstit.a"
  "$EXA_BUILDS/mfem/install_cpu/lib/libmfem.a"
  "$EXA_BUILDS/hypre/src/hypre_cpu/lib/libHYPRE.a"
  "$EXA_BUILDS/metis-5.1.0/install_cpu/lib/libmetis.a" -lz
  "$EXA_BUILDS/ExaCMech/install_cpu/lib/libecmech.a"
  "$EXA_BUILDS/ExaCMech/install_cpu/lib/libsnls.a"
  "$EXA_BUILDS/RAJA/install_cpu/lib/libRAJA.a"
  "$EXA_BUILDS/camp/install_cpu/lib/libcamp.a" -ldl)
SRC="$EXA/src/models/mechanics_umat.cpp"

mkdir -p build

echo "== driver and test UMAT (g++, shared by all arms) =="
mpicxx "${FLAGS[@]}" "${INCLUDES[@]}" -c src/exa_defgrad_bench.cpp -o build/exa_defgrad_bench.o
g++ -O2 -shared -fPIC "$EXA/src/umats/umat.cxx" -o build/libexaumat.so

echo "== gxx =="
mpicxx "${FLAGS[@]}" "${INCLUDES[@]}" "${FORCE[@]}" -c "$SRC" -o build/umat_gxx.o

for arm in rcbase annotated; do
  echo "== $arm =="
  defs=()
  [[ $arm == annotated ]] && defs=("${ANNOT[@]}")
  DEBUG_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" "${INCLUDES[@]}" "${FORCE[@]}" ${defs[@]+"${defs[@]}"} \
    -c "$SRC" -o "build/umat_$arm.o" > "build/umat_$arm.log" 2>&1
  DEBUG_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" "${INCLUDES[@]}" "${FORCE[@]}" ${defs[@]+"${defs[@]}"} \
    -S -emit-llvm "$SRC" -o "build/umat_$arm.ll" >> "build/umat_$arm.log" 2>&1
  # A dropped annotation, a rule that does not parse, or a guard whose check
  # cannot be built each leave the code unrewritten and correct, so none fails
  # the build. They are warnings; read them.
  { grep -E "warning:" "build/umat_$arm.log" | grep -v "different data layouts\|deprecated\|-Wunused" | sort -u || true; } | sed 's/^/  /'
done

for arm in gxx rcbase annotated; do
  # The arm object goes first. reactant-clang puts the dynamic initializers of
  # inline variables (DynamicFunctionLoader<...>::loaded_libraries, used by the
  # UMAT loader) in the variables' comdat groups, g++ does not; linked after
  # a g++ object that defines the same group, its copy is discarded while its
  # .init_array entry still points at it, and ld refuses.
  mpicxx "build/umat_$arm.o" build/exa_defgrad_bench.o "${LIBS[@]}" -o "build/exa_defgrad_bench_$arm"
done

echo
echo "== did the rules fire? =="
# Per function, in each arm's IR: size checks (the guards' TotalSize() == 9
# tests, `icmp eq i32 %n, 9`) and calls by exact mangled name. A rewritten
# site is a check with the replacement on one side (kernels::Mult/MultAtB,
# inlined, or a call to CalcInverse/MultAAt) and the original call on the
# other, so the original still appears once per site; the checks are what the
# control does not have. Which of these functions ModelSetup inlines differs
# between arms, so all are listed. Read the count against rcbase.
for fn in _ZN15AbaqusUmatModel18CalcIncrEndDefGradERKN4mfem15ParGridFunctionE \
          _Z22CalcPolarDecompDefGradRN4mfem11DenseMatrixES1_S1_d \
          _Z18CalcEulerianStrainRN4mfem11DenseMatrixERKS0_ \
          _ZN15AbaqusUmatModel22CalcEulerianStrainIncrERN4mfem11DenseMatrixERKS1_ \
          _ZN15AbaqusUmatModel22CalcLogStrainIncrementERN4mfem11DenseMatrixERKS1_ \
          _ZN15AbaqusUmatModel10ModelSetupEiiiiRKN4mfem6VectorES3_S3_; do
  echo "  $(echo "$fn" | c++filt | sed 's/(.*//')"
  for arm in rcbase annotated; do
    body=$(awk -v fn="$fn" '$0 ~ "^define .*@"fn"\\(" {p=1} p {print} p && /^}/ {exit}' "build/umat_$arm.ll")
    if [[ -z $body ]]; then printf '    %-9s (inlined into its callers)\n' "$arm"; continue; fi
    n() { grep -cE "$1" <<< "$body" || true; }
    printf '    %-9s checks %-2s  Invert %s  Mult %s  MultAtB %s  MultABt %s  MultAAt %s  CalcInverse %s\n' "$arm" \
      "$(n 'icmp eq i32 %[0-9]+, 9$')" "$(n '@_ZN4mfem11DenseMatrix6InvertEv\(')" \
      "$(n '@_ZN4mfem4MultERKNS_11DenseMatrixES2_RS0_\(')" "$(n '@_ZN4mfem7MultAtBERKNS_11DenseMatrixES2_RS0_\(')" \
      "$(n '@_ZN4mfem7MultABtERKNS_11DenseMatrixES2_RS0_\(')" "$(n '@_ZN4mfem7MultAAtERKNS_11DenseMatrixERS0_\(')" \
      "$(n '@_ZN4mfem11CalcInverseERKNS_11DenseMatrixERS0_\(')"
  done
done
