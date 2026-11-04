#!/usr/bin/env bash
#
# Builds every program of the quadrature benchmark into build/.
#
#   ./build.sh [program ...]
#       default: quad_bench ex1 ex14 ex26 abs-l1-jacobi mg-abs-l1-jacobi
#
# The rules in src/tessera_quadrature.hpp pick the fewest Gauss points that
# integrate a form exactly, from facts the application states about it. The
# programs, each a copy of an MFEM example or miniapp in two versions:
#
#   src/<prog>.cpp           as MFEM ships it            (gxx and rcbase arms)
#   src/<prog>.tessera.cpp   plus the facts, one line    (annotated arm)
#                            each, e.g.
#                              TESSERA_GUARANTEES("affine_coefficients(a)");
#
# quad_bench is written for this benchmark; mg-abs-l1-jacobi has no fact of
# its own (it gets the ones in ds-common, which it links). abs-l1-jacobi has
# none: its one AddDomainIntegrator call adds a mass, diffusion or Maxwell
# integrator, so no fact line placed before it is true, and both arms build
# the same source. The MFEM functions
# the rules match, query and call are annotated in MFEM's own headers
# (annotations/mfem.patch).
#
# Arms, all with -O2 -std=c++17 -march=native and -include tessera_quadrature.hpp
# (gated on TESSERA_ENABLE_ANNOTATIONS, so it adds nothing to the other arms):
#   gxx        g++                                         (serial programs)
#   rcbase     reactant-clang, annotations off: the control
#   annotated  reactant-clang, -DMFEM_ENABLE_TESSERA_ANNOTATIONS
#              -DTESSERA_ENABLE_ANNOTATIONS
# Quote rcbase vs annotated; gxx shows rcbase is not slow.
#
# Libraries: quad_bench and the examples link $MFEM_DIR (serial, LAPACK,
# -march=native) as build/<prog>_<arm>, and the same objects are linked again
# against $MFEM_NOARCH_DIR (built without -march=native) as
# build/<prog>_<arm>_noarch. The diag-smoothers miniapps need MPI and link
# $MFEM_MPI_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

SERIAL=(quad_bench ex1 ex14 ex26)
PARALLEL=(abs-l1-jacobi mg-abs-l1-jacobi)
PROGS=("$@")
[[ ${#PROGS[@]} -gt 0 ]] || PROGS=("${SERIAL[@]}" "${PARALLEL[@]}")
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-900}"
ANNOT_DEFINES=(-DMFEM_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS)
REACTANT_FLAGS=("${RC[@]:1}")

require "reactant-clang" "${RC[0]}"
require "OpenBLAS" "$OPENBLAS_DIR/lib"
for d in "$MFEM_DIR" "$MFEM_NOARCH_DIR" "$MFEM_MPI_DIR"; do require "libmfem.a" "$d/libmfem.a"; done
grep -q 'IsAffine' "$MFEM_DIR/mesh/mesh.hpp" || { echo "MFEM is not annotated; apply annotations/mfem.patch" >&2; exit 1; }

for prog in "${PROGS[@]}" ds-common; do
  [[ -f src/$prog.tessera.cpp ]] && same_but "src/$prog.cpp" "src/$prog.tessera.cpp" 'TESSERA_GUARANTEES\('
done
mkdir -p build

mk() { sed -n "s/^$2 *= *//p" "$1/config/config.mk"; }
is_parallel() { [[ " ${PARALLEL[*]} " == *" $1 "* ]]; }

# compile <name> <arm> <mfem dir>: src/<name>[.tessera].cpp -> build/<name>_<arm>.o
compile() {
  local name=$1 arm=$2 mfem=$3 src="src/$1.cpp" obj="build/$1_$2.o" log="build/$1_$2.log"
  [[ $arm == annotated && -f src/$name.tessera.cpp ]] && src="src/$name.tessera.cpp"
  local flags=(-O2 -std=c++17 -march=native "-I$mfem" "-I$(mk "$mfem" MFEM_SOURCE_DIR)"
               -include "$HERE/src/tessera_quadrature.hpp")
  [[ $(mk "$mfem" MFEM_USE_MPI) == YES ]] && flags+=($(mpicxx --showme:compile) $(mk "$mfem" MFEM_TPLFLAGS))
  if [[ $arm == gxx ]]; then
    g++ "${flags[@]}" -c "$src" -o "$obj" > "$log" 2>&1 || { tail -20 "$log" >&2; exit 1; }
    return
  fi
  local defs=(); [[ $arm == annotated ]] && defs=("${ANNOT_DEFINES[@]}")
  local rc=0
  DEBUG_REACTANT=1 timeout "$COMPILE_TIMEOUT" "${RC[0]}" "${REACTANT_FLAGS[@]}" "${flags[@]}" \
    ${defs[@]+"${defs[@]}"} -c "$src" -o "$obj" > "$log" 2>&1 || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "--- $src ($arm) failed; last 40 filtered lines of $log ---" >&2
    grep -vE "found loop with|^ " "$log" | tail -40 >&2
    exit $rc
  fi
  # A rule that does not parse, or a guard whose check cannot be built, leaves
  # the call unrewritten and the program correct; only a warning says so.
  grep -E "warning:" "$log" | grep -v "different data layouts" | sort -u | tail -5 || true
}

# link <exe> <mfem dir> <objects...>
link() {
  local exe=$1 mfem=$2; shift 2
  local cxx=g++ ext=(-lrt)
  if [[ $(mk "$mfem" MFEM_USE_MPI) == YES ]]; then
    cxx=mpicxx; ext=(-L"$mfem/miniapps/common" -lmfem-common $(mk "$mfem" MFEM_EXT_LIBS))
  fi
  $cxx "$@" -L"$mfem" -lmfem -L"$OPENBLAS_DIR/lib" -lopenblas -Wl,-rpath,"$OPENBLAS_DIR/lib" \
    "${ext[@]}" -lm -o "$exe"
}

# The miniapps' shared code, compiled once per arm.
for prog in "${PROGS[@]}"; do
  if is_parallel "$prog"; then
    for arm in rcbase annotated; do compile ds-common "$arm" "$MFEM_MPI_DIR"; done
    break
  fi
done

for prog in "${PROGS[@]}"; do
  if is_parallel "$prog"; then
    for arm in rcbase annotated; do
      compile "$prog" "$arm" "$MFEM_MPI_DIR"
      link "build/${prog}_$arm" "$MFEM_MPI_DIR" "build/${prog}_$arm.o" "build/ds-common_$arm.o"
      echo "  built build/${prog}_$arm"
    done
  else
    for arm in gxx rcbase annotated; do
      compile "$prog" "$arm" "$MFEM_DIR"
      link "build/${prog}_$arm" "$MFEM_DIR" "build/${prog}_$arm.o"
      [[ $arm != gxx ]] && link "build/${prog}_${arm}_noarch" "$MFEM_NOARCH_DIR" "build/${prog}_$arm.o"
      echo "  built build/${prog}_$arm$([[ $arm != gxx ]] && echo " and build/${prog}_${arm}_noarch")"
    done
  fi
done

if [[ " ${PROGS[*]} " == *" quad_bench "* ]]; then
  echo
  echo "== did the rules fire? (quad_bench prints the points per element each integrator used) =="
  for arm in gxx rcbase annotated; do
    printf '  %-9s %s\n' "$arm" "$("build/quad_bench_$arm" -p 3 -r 1 -pa 2>&1 | grep '^points')"
  done
  echo "  expected: rcbase and gxx 125/125/64, annotated 64/64/8"
fi
