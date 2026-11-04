#!/usr/bin/env bash
#
# gawk 5.3.2 with the Tessera rules in MPFR's header.
#
#   ./build.sh        -> build/gawk-rcbase, build/gawk-tessera
#
# Only mpfr.c goes through reactant-clang: it is the one file that calls
# mpfr_pow, so the only place the rule can fire. Every other file is built once
# by the system clang and linked into both arms. (reactant-clang runs the
# Reactant pipeline even without -fplugin, and on support/regex.c it ran
# >10 min and >14 GB.)
#
#   rcbase   mpfr.c with reactant-clang
#   tessera  mpfr.c with reactant-clang and -DMPFR_ENABLE_TESSERA_ANNOTATIONS
#
# Both link the same libmpfr.a from $MPFR_DIR, built by gcc.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
require "gawk source" "$GAWK_DIR/configure"
require "libmpfr.a" "$MPFR_DIR/src/.libs/libmpfr.a"
require "reactant-clang" "${RC[0]}"

CC_SHARED="${CC_SHARED:-clang-19}"
RC_CMD="${RC[*]} -fno-exceptions"
CPPFLAGS="-I$MPFR_DIR/src"

echo "== gawk $(git -C "$GAWK_DIR" describe --tags), MPFR $(git -C "$MPFR_DIR" rev-parse --short HEAD), shared files: $CC_SHARED =="
mkdir -p build
cd build
if [[ ! -f Makefile ]]; then
  "$GAWK_DIR/configure" CC="$CC_SHARED" CFLAGS="-O2 -march=native" CPPFLAGS="$CPPFLAGS" \
      LDFLAGS="-L$MPFR_DIR/src/.libs" > configure.log 2>&1
fi
make -j16 -C support > make.log 2>&1
# -o: never regenerate the parser in $GAWK_DIR (a fresh checkout makes awkgram.y look newer)
NOREGEN=(-o "$GAWK_DIR/awkgram.c")
make -j16 "${NOREGEN[@]}" gawk >> make.log 2>&1

for arm in rcbase tessera; do
  defs=""; [[ $arm == tessera ]] && defs="-DMPFR_ENABLE_TESSERA_ANNOTATIONS"
  rm -f mpfr.o
  make mpfr.o CC="$RC_CMD" CPPFLAGS="$CPPFLAGS $defs" > "mpfr_$arm.log" 2>&1
  make "${NOREGEN[@]}" gawk >> "mpfr_$arm.log" 2>&1
  cp gawk "gawk-$arm"
  echo "  built build/gawk-$arm"
done
rm -f mpfr.o   # so a plain `make` never reuses one arm's object
