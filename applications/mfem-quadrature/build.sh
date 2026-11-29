#!/usr/bin/env bash
#
# Builds every program of the quadrature benchmark into build/.
#
#   ./build.sh [program ...]
#       default: ex1 ex14 ex26 abs-l1-jacobi mg-abs-l1-jacobi
#
# The rules in src/tessera_quadrature.hpp pick the fewest Gauss points that
# integrate a form exactly. MFEM states the fact each rule needs, in the
# constructors of its integrators (annotations/mfem.patch): one built from a
# ConstantCoefficient has an affine coefficient or a constant source. So every
# program is compiled as MFEM ships it, src/<prog>.cpp, in every arm; the arms
# differ only in the -D defines below.
#
# Arms, all with -O2 -std=c++17 -march=native and -include tessera_quadrature.hpp
# (gated on TESSERA_ENABLE_ANNOTATIONS, so it adds nothing to the other arms):
#   gxx        g++                                         (serial programs)
#   rcbase     reactant-clang, annotations off: the control
#   annotated  reactant-clang, -DMFEM_ENABLE_TESSERA_ANNOTATIONS
#              -DTESSERA_ENABLE_ANNOTATIONS
# Quote rcbase vs annotated; gxx shows rcbase is not slow.
#
# Libraries: the examples link $MFEM_DIR (serial, no LAPACK,
# -march=native) as build/<prog>_<arm>, and the same objects are linked again
# against $MFEM_NOARCH_DIR (built without -march=native) as
# build/<prog>_<arm>_noarch. The diag-smoothers miniapps need MPI and link
# $MFEM_MPI_DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

SERIAL=(ex1 ex14 ex26)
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

mkdir -p build

mk() { sed -n "s/^$2 *= *//p" "$1/config/config.mk"; }
is_parallel() { [[ " ${PARALLEL[*]} " == *" $1 "* ]]; }

# compile <name> <arm> <mfem dir>: src/<name>.cpp -> build/<name>_<arm>.o
compile() {
  local name=$1 arm=$2 mfem=$3 src="src/$1.cpp" obj="build/$1_$2.o" log="build/$1_$2.log"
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

# Did the rules fire? Each rewritten add first calls the rule's mesh check,
# tq_affine_hexes_bf or _lf (src/tessera_quadrature.hpp); the other arms
# never do. Counted per function of each annotated program; ds-common's
# functions (linked into both miniapps) are counted on their own line.
checks() {  # checks <exe> own|ds_common
  objdump -d --no-show-raw-insn -C "$1" | awk -v want="$2" '
    /^[0-9a-f]+ <.*>:$/ { ds = index($0, "<ds_common::") > 0 }
    /call +[0-9a-f]+ <tq_affine_hexes_(bf|lf)\(/ { if ((want == "ds_common") == ds) n++ }
    END { print n + 0 }'
}
echo
echo "== rewritten adds (calls to the rules' mesh check) =="
for prog in "${PROGS[@]}"; do printf '  %-18s %s\n' "$prog" "$(checks "build/${prog}_annotated" own)"; done
for prog in "${PROGS[@]}"; do
  if is_parallel "$prog"; then
    printf '  %-18s %s\n' "ds-common" "$(checks "build/${prog}_annotated" ds_common)"; break
  fi
done
echo "  expected: ex1 2, ex14 2, ex26 3, abs-l1-jacobi 0 (Maxwell reaches its add),"
echo "            mg-abs-l1-jacobi 0 (its source is a FunctionCoefficient), ds-common 4"
