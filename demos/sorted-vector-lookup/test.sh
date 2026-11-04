#!/usr/bin/env bash
#
# Checks which lookups in tests/rewrites.cpp and tests/escapes.cpp Tessera
# rewrites, by compiling each with reactant-clang to LLVM IR and running
# FileCheck on the result: once with the annotations in src/Vec.h on (CHECK),
# once with them off (NOANNOT).
#
#   ./test.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "reactant-clang" "${RC[0]}"
mkdir -p build
require "FileCheck" "$FILECHECK"
status=0
for test in rewrites escapes; do
  for run in "CHECK -DVEC_ENABLE_TESSERA_ANNOTATIONS" "NOANNOT"; do
    read -r prefix defs <<< "$run"
    ll="build/${test}_$prefix.ll"
    "${RC[@]}" -fno-exceptions -O2 -Isrc $defs -S -emit-llvm "tests/$test.cpp" -o "$ll" \
      > "build/${test}_$prefix.log" 2>&1
    if "$FILECHECK" --check-prefix="$prefix" "tests/$test.cpp" --input-file="$ll"; then
      echo "PASS  $test $prefix"
    else
      echo "FAIL  $test $prefix  (IR in $ll)"
      status=1
    fi
  done
done
exit $status
