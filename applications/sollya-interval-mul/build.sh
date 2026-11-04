#!/usr/bin/env bash
#
# Sollya with the Tessera rules in its interval header (mpfi-compat.h), which
# give sollya_mpfi_mul a fast path for each of the two cases that are common
# in practice, each one branch of the wrapper, taken when its guard holds:
#
#   bounded, non-empty, neither zero:  sollya_mpfi.mul(rop, x, y) -> mpfi.mul(rop, x, y)
#   bounded, non-empty, either zero:   sollya_mpfi.mul(rop, x, y) -> mpfi.set_ui(rop, 0)
#
# Anything else (empty, NaN, infinite) still calls the wrapper.
#
#   ./build.sh      -> build/sollya-clang, build/sollya-rcbase,
#                             build/sollya-tessera
#
# Only $RC_FILES go through reactant-clang: taylorform.c holds the Taylor-model
# product loop (multiplication_TM) and polynomialBoundSharp, where supnorm's
# sollya_mpfi_mul calls are. Every other file is built once by the system
# clang and linked into both arms. (infnorm.c cannot be one of them: Reactant's
# MLIR inliner, which inlines every call to a function defined in the same
# file, blows up on it, >118 GB.)
#
#   clang    every file with the system clang, the ordinary build
#   rcbase   $RC_FILES with reactant-clang
#   tessera  $RC_FILES with reactant-clang, -DSOLLYA_ENABLE_TESSERA_ANNOTATIONS
#            and -DMPFI_ENABLE_TESSERA_ANNOTATIONS (MPFR's rules stay off)
#
# Both link the same libmpfi.a (clang), libmpfr.a (gcc) and libfplll.a (clang).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
require "Sollya source" "$SOLLYA_DIR/configure"
require "libmpfi.a" "$MPFI_DIR/build/src/.libs/libmpfi.a"
require "reactant-clang" "${RC[0]}"
RC_FILES=(${RC_FILES:-taylorform})

CC_SHARED="${CC_SHARED:-clang-19}"
CXX_SHARED="${CXX_SHARED:-clang++-19}"
RC_CMD="${RC[*]} -fno-exceptions"

echo "== Sollya $(git -C "$SOLLYA_DIR" rev-parse --short HEAD), MPFI $(git -C "$MPFI_DIR" describe --tags)," \
     "fplll $(git -C "$FPLLL_DIR" describe --tags), MPFR $(git -C "$MPFR_DIR" rev-parse --short HEAD)," \
     "shared files: $CC_SHARED, reactant-clang: ${RC_FILES[*]} =="
mkdir -p build
cd build
if [[ ! -f Makefile ]]; then
  "$SOLLYA_DIR/configure" --disable-shared CC="$CC_SHARED" CXX="$CXX_SHARED" CFLAGS=-O2 CXXFLAGS=-O2 \
      --with-mpfr-include="$MPFR_DIR/src" --with-mpfr-lib="$MPFR_DIR/src/.libs" \
      --with-mpfi-include="$MPFI_DIR/src" --with-mpfi-lib="$MPFI_DIR/build/src/.libs" \
      --with-fplll-include="$FPLLL_DIR/fplll" --with-fplll-lib="$FPLLL_DIR/fplll/.libs" > configure.log 2>&1
fi
# The objects of $RC_FILES are removed after each build, so this is all clang.
make -j16 sollya > make.log 2>&1
cp sollya sollya-clang
echo "  built build/sollya-clang"

# A compile that runs away (see infnorm.c above) fails instead of taking the
# machine with it.
ulimit -v $((32 * 1024 * 1024))
for arm in rcbase tessera; do
  defs=""; [[ $arm == tessera ]] && defs="-DSOLLYA_ENABLE_TESSERA_ANNOTATIONS -DMPFI_ENABLE_TESSERA_ANNOTATIONS"
  : > "rc_$arm.log"
  for f in "${RC_FILES[@]}"; do
    rm -f "$f.lo" "$f.o"
    make "$f.lo" CC="$RC_CMD" CPPFLAGS="$defs" >> "rc_$arm.log" 2>&1
  done
  make sollya >> "rc_$arm.log" 2>&1
  cp sollya "sollya-$arm"
  echo "  built build/sollya-$arm"
done
# so a plain `make` never reuses one arm's objects
for f in "${RC_FILES[@]}"; do rm -f "$f.lo" "$f.o"; done
