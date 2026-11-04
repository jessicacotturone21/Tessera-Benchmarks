#!/usr/bin/env bash
#
# Builds every MPFR microbenchmark in src/ in three arms into build/.
#
#   ./build.sh [benchmark ...]     default: every src/*.c
#
#   gxx        gcc, no Reactant                    -> build/<stem>_gxx
#   rcbase     reactant-clang, annotations off     -> build/<stem>_rcbase
#   annotated  reactant-clang, -DMPFR_ENABLE_TESSERA_ANNOTATIONS
#                                                  -> build/<stem>_annotated
#
# rcbase is the control -- compiler held fixed, the annotation define the only
# difference. gxx is the independent reference. Quote rcbase vs annotated.
#
# The tessera_op annotations are on MPFR's declarations in $MPFR_DIR/src/mpfr.h
# (annotations/mpfr.patch). The rules are in src/tessera_mpfr_rules.h or, where
# a rule would interfere with another benchmark, in the benchmark itself.
#
# The library is built once, annotation-free, by gcc, and shared by every arm:
# the annotations are bare attributes on declarations, which gcc ignores (gcc
# -O2 -c src/mul.c with and without the define gives byte-identical objects).
# Every rule's right-hand side already exists in a stock build.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

BENCHES=("$@")
[[ ${#BENCHES[@]} -gt 0 ]] || BENCHES=($(cd src && ls *.c | sed 's/\.c$//'))
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-900}"
MPFR_LIB="$MPFR_DIR/src/.libs/libmpfr.a"
require "libmpfr.a" "$MPFR_LIB"
require "reactant-clang" "${RC[0]}"
grep -q 'MPFR_ENABLE_TESSERA_ANNOTATIONS' "$MPFR_DIR/src/mpfr.h" ||
  { echo "mpfr.h is not annotated; apply annotations/mpfr.patch" >&2; exit 1; }

# -I must point at src/, not the tree root: mpfr.h, the file carrying the
# annotations, is $MPFR_DIR/src/mpfr.h. With -I$MPFR_DIR the include falls
# through to /usr/include/mpfr.h, the define guards nothing, and the annotated
# arm silently compiles as an unannotated one.
FLAGS=(-O2 -march=native "-I$MPFR_DIR/src" -Isrc)
mkdir -p build

for b in "${BENCHES[@]}"; do
  for arm in gxx rcbase annotated; do
    obj="build/${b}_$arm.o" log="build/${b}_$arm.log"
    if [[ $arm == gxx ]]; then
      gcc "${FLAGS[@]}" -c "src/$b.c" -o "$obj" > "$log" 2>&1 || { tail -20 "$log" >&2; exit 1; }
    else
      defs=(); [[ $arm == annotated ]] && defs=(-DMPFR_ENABLE_TESSERA_ANNOTATIONS)
      rc=0
      DEBUG_REACTANT=1 timeout "$COMPILE_TIMEOUT" "${RC[@]}" -fno-exceptions "${FLAGS[@]}" ${defs[@]+"${defs[@]}"} \
        -c "src/$b.c" -o "$obj" > "$log" 2>&1 || rc=$?
      if [[ $rc -ne 0 ]]; then
        echo "--- $b ($arm) failed; last 40 filtered lines of $log ---" >&2
        grep -vE "found loop with|^ " "$log" | tail -40 >&2
        exit $rc
      fi
    fi
    # Linked with gcc in every arm, so the link step is identical across arms.
    gcc "$obj" "$MPFR_LIB" -lgmp -lm -o "build/${b}_$arm"
  done
  # The calls whose count differs between rcbase and annotated: the rewrite,
  # if it fired. (nm -u cannot tell: the plugin keeps a reference to every
  # annotated op, called or not.)
  calls() { objdump -dr "build/${b}_$1.o" | grep -oE 'R_X86_64_PLT32\s+mpfr_[a-z0-9_]+' | awk '{print $2}' | sort | uniq -c; }
  printf '  %-26s %s\n' "$b" "$(diff <(calls rcbase) <(calls annotated) | grep -E '^[<>]' |
                                 sed 's/^< */rcbase /; s/^> */annotated /' | xargs | sed 's/ \(rcbase\|annotated\) /; \1 /g')"
done
