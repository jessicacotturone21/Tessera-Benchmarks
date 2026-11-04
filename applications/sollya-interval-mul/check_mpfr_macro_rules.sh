#!/usr/bin/env bash
#
# MPFR's mpfr_mul_ui/mpfr_div_ui macros (mpfr.h), replaced by Tessera rules.
#
# For a literal power of two the macros call mpfr_mul_2si instead, using
# __builtin_constant_p and __builtin_ctzl. mpfr.h now carries the same thing as
# two rules:
#
#   if constant(n) && power_of_two(n), mpfr.mul_ui(rop, x, n, rnd) -> mpfr.mul_2ui(rop, x, log2(n), rnd)
#   if constant(n) && power_of_two(n), mpfr.div_ui(rop, x, n, rnd) -> mpfr.div_2ui(rop, x, log2(n), rnd)
#
# constant(n) is the rules' __builtin_constant_p: it is always settled at
# compile time, so the rules never add a check at run time.
#
# Sollya's supnorm.c divides by 32 and by 2 this way (mpfr_div_ui(..., 32, ...)
# with "exact, 32 is a power of 2" beside it). It is built three ways:
#
#   macro     the system clang, MPFR's macros on: the ordinary build
#   nomacro   reactant-clang, -DMPFR_USE_NO_MACRO (MPFR's switch for turning
#             its macros off), no rules
#   rules     reactant-clang, -DMPFR_USE_NO_MACRO, MPFR's rules on
#
# and for each one this lists the MPFR calls supnorm.o makes and checks that
# Sollya, linked with it, still gives the reference output on its supnorm test.
# The rules arm should do what the macro arm does: no mpfr_div_ui by a
# literal left, and nothing checked at run time.
#
# Needs build/ from build.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE/build"
RC_CMD="${RC[*]} -fno-exceptions"
T="$SOLLYA_DIR/tests-tool"

# See build.sh.
ulimit -v $((32 * 1024 * 1024))
for arm in macro nomacro rules; do
  case $arm in
    macro)   cc="clang-19"; defs="" ;;
    nomacro) cc="$RC_CMD"; defs="-DMPFR_USE_NO_MACRO" ;;
    rules)   cc="$RC_CMD"; defs="-DMPFR_USE_NO_MACRO -DMPFR_ENABLE_TESSERA_ANNOTATIONS" ;;
  esac
  rm -f supnorm.lo supnorm.o
  make supnorm.lo CC="$cc" CPPFLAGS="$defs" > "macro_$arm.log" 2>&1
  make sollya >> "macro_$arm.log" 2>&1
  cp supnorm.o "supnorm-$arm.o"
  cp sollya "sollya-macro-$arm"

  echo "== $arm: MPFR scaling calls in supnorm.o =="
  objdump -dr --no-show-raw-insn "supnorm-$arm.o" \
    | grep -oE 'R_X86_64_PLT32\s+mpfr_(mul|div)_(ui|2ui|2si)\b' | awk '{print $2}' | sort | uniq -c
  # sollya exits 3 on success
  if { GNUTERM=unknown "./sollya-macro-$arm" < "$T/check015.sollya" 2>&1 || true; } \
       | cmp -s - "$T/check015.sollya.reference"; then
    echo "  check015 (supnorm): matches the reference"
  else
    echo "  check015 (supnorm): DIFFERS from the reference"
  fi
done
# so a plain `make` never reuses one arm's object
rm -f supnorm.lo supnorm.o
make sollya > /dev/null 2>&1
