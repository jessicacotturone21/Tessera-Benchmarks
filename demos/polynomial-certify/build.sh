#!/usr/bin/env bash
#
# Fit and certify a polynomial with LAPACK, MPFR and MPFI (src/certify_bench.c),
# each library's rule in its own header:
#
#   lapacke.h  if SPD(a), LAPACKE_dgesv -> LAPACKE_dposv
#              fact: ../ridge-regression/src/gram.h, form_gram_matrix
#              guarantees SPD
#   mpfr.h     if constant(n) && power_of_two(n), mpfr_mul_ui / mpfr_div_ui
#              -> mpfr_mul_2ui / mpfr_div_2ui by log2(n)
#   mpfi.h     the same for mpfi_mul_ui / mpfi_div_ui, which, unlike MPFR,
#              has no macro doing it
#
#   ./build.sh     -> build/certify_{macro,rcbase,tessera}
#
# Arms, all certify_bench.c through reactant-clang:
#   macro    MPFR's macros on (as code is built today), no rules: MPFR's
#            literal powers of two are shifts already, MPFI's are not
#   rcbase   -DMPFR_USE_NO_MACRO, no rules
#   tessera  -DMPFR_USE_NO_MACRO and every library's annotations: the rules
#            do what the MPFR macros did, and the same for MPFI and LAPACK
# gram.c is built once with gcc.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

GRAM="$HERE/../ridge-regression/src"
require "libmpfr.a" "$MPFR_DIR/src/.libs/libmpfr.a"
require "libmpfi.a" "$MPFI_DIR/build/src/.libs/libmpfi.a"
require "reactant-clang" "${RC[0]}"
INC=("-I$GRAM" "-I$OPENBLAS_DIR/include" "-I$MPFI_DIR/src" "-I$MPFR_DIR/src")
LIBS=("$MPFI_DIR/build/src/.libs/libmpfi.a" "$MPFR_DIR/src/.libs/libmpfr.a" -lgmp
      "-L$OPENBLAS_DIR/lib" -lopenblas "-Wl,-rpath,$OPENBLAS_DIR/lib" -lm)
declare -A DEFS=([macro]="" [rcbase]="-DMPFR_USE_NO_MACRO"
  [tessera]="-DMPFR_USE_NO_MACRO -DTESSERA_ENABLE_ANNOTATIONS -DGRAM_ENABLE_TESSERA_ANNOTATIONS -DMPFR_ENABLE_TESSERA_ANNOTATIONS -DMPFI_ENABLE_TESSERA_ANNOTATIONS")

echo "== build =="
mkdir -p build
gcc -O2 -march=native -Wno-attributes "${INC[@]}" -c "$GRAM/gram.c" -o build/gram.o
# A compile that runs away fails instead of taking the machine with it (see
# applications/sollya-interval-mul/build.sh).
ulimit -v $((32 * 1024 * 1024))
for arm in macro rcbase tessera; do
  "${RC[@]}" -fno-exceptions -O2 -march=native "${INC[@]}" ${DEFS[$arm]} -c src/certify_bench.c -o "build/certify_$arm.o" \
    > "build/certify_$arm.log" 2>&1 || { tail -20 "build/certify_$arm.log" >&2; exit 1; }
  gcc "build/certify_$arm.o" build/gram.o "${LIBS[@]}" -o "build/certify_$arm"
  printf '  %-8s calls: %s\n' "$arm" "$(objdump -dr "build/certify_$arm.o" |
    grep -oE 'R_X86_64_PLT32\s+(LAPACKE_d(gesv|posv)|mpf[ri]_(mul|div)_(ui|2ui|2si))\b' |
    awk '{print $2}' | sort | uniq -c | xargs)"
done
