#!/usr/bin/env bash
#
# A guarantee and a rule in a library header, and a program with no
# annotations of its own:
#
#   src/Vec.h             deduplicate() guarantees sorted;
#                         if sorted(this), vec.contains(this, x) (linear) ->
#                         vec.binary_search(this, x) (binary search)
#   src/application.cpp   ids.deduplicate(); ids.contains(q) in a loop
#
#   ./build.sh     -> build/lookup_{rcbase,tessera,manual}
#
# Arms, all from application.cpp, all through reactant-clang:
#   rcbase    no annotations: linear scan
#   tessera   -DVEC_ENABLE_TESSERA_ANNOTATIONS
#   manual    -DMANUAL_BSEARCH: binary_search written by hand
#
# The Vec library is built once with g++ and linked into every arm.
#
# ./test.sh checks which lookups Tessera rewrites (tests/rewrites.cpp).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "reactant-clang" "${RC[0]}"
declare -A DEFS=([rcbase]="" [tessera]="-DVEC_ENABLE_TESSERA_ANNOTATIONS" [manual]="-DMANUAL_BSEARCH")

echo "== build =="
mkdir -p build
g++ -O2 -march=native -Isrc -c src/Vec.cpp -o build/Vec.o
for arm in rcbase tessera manual; do
  "${RC[@]}" -fno-exceptions -O2 -march=native -Isrc ${DEFS[$arm]} -c src/application.cpp -o "build/lookup_$arm.o" \
    > "build/lookup_$arm.log" 2>&1 || { tail -20 "build/lookup_$arm.log" >&2; exit 1; }
  g++ "build/lookup_$arm.o" build/Vec.o -o "build/lookup_$arm"
  printf '  %-8s calls: %s\n' "$arm" \
    "$(objdump -dr "build/lookup_$arm.o" | grep -oE '_ZN3Vec(8contains|13binary_search)Ei' |
       sed 's/_ZN3Vec[0-9]*//; s/Ei$//' | sort | uniq -c | xargs)"
done
