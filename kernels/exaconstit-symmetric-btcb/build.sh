#!/usr/bin/env bash
# Build both arms of the ExaConstit B^T C B conditional-rewrite benchmark.
#
#   ./build.sh [--verify-ir]
#
# Produces build/exaconstit_btcb_rw and build/exaconstit_btcb_base.
#
# THE TWO ARMS ARE THE SAME FIXTURE THROUGH DIFFERENT PIPELINES
#
# Unlike the mfem/ benchmarks, which switch arms with -D defines and rebuild the
# source, both arms here compile the SAME exaconstit_btcb_bench.mlir. Only the
# enzymexlamlir-opt invocation differs. kernels.o and support.o are built once
# and linked into both, so they cannot contribute to a measured difference.
#
# The base arm removes the tessera.optimizations block from the fixture with sed
# and lowers the rest, emitting the unguarded call, so this is the minimal way to
# get "same code, no rewrite" rather than a separately-written control.
#
# NO LTO, AND THE KERNELS ARE A SEPARATE TU ON PURPOSE. If the two kernels were
# visible to the optimizer at the call sites it could inline them differently in
# the two arms -- one is called from one block, the other from another -- and a
# differential-inlining artifact would masquerade as the rewrite's win.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
mkdir -p "$HERE/build"
cd "$HERE/build"

OPT="$ENZYMEXLA_OPT"
TRANS="$MLIR_TRANSLATE"
CC="${CC:-clang}"

# -march=native is shared by BOTH arms and must stay that way. Putting it in one
# would reintroduce exactly the codegen confound the same-fixture design exists
# to remove. It matters here: the guard's 15 scalar fcmps only fold into
# <8 x double> / <4 x double> compares when the target has the vector width.
CFLAGS="${CFLAGS:--O2 -march=native -std=c11}"

for tool in "$OPT" "$TRANS"; do
  [ -x "$tool" ] || { echo "not executable: $tool" >&2; exit 1; }
done

FIXTURE=../src/exaconstit_btcb_bench.mlir

echo "== lowering =="
# Rewritten: rules parsed, matched into a guard, guard lowered to a branch.
"$OPT" "$FIXTURE" \
    -parse-optimization-rules -tessera-apply-pdl \
    -tessera-lower-guards -tessera-to-llvm > btcb_rw.mlir
# Base: no rewrite. The same fixture with its rules block removed.
sed '/^  tessera\.optimizations {/,/^  }/d' "$FIXTURE" | "$OPT" - -tessera-to-llvm > btcb_base.mlir

echo "== translating =="
for arm in rw base; do
  "$TRANS" --mlir-to-llvmir "btcb_$arm.mlir" > "btcb_$arm.ll"
  $CC $CFLAGS -c "btcb_$arm.ll" -o "btcb_$arm.o"
done

echo "== kernels and support (built ONCE, shared by both arms) =="
$CC $CFLAGS -I../src -c ../src/exaconstit_btcb_kernels.c -o exaconstit_btcb_kernels.o
$CC $CFLAGS -I../src -c ../src/exaconstit_btcb_support.c -o exaconstit_btcb_support.o

echo "== linking =="
for arm in rw base; do
  $CC "btcb_$arm.o" exaconstit_btcb_kernels.o exaconstit_btcb_support.o \
      -lm -o "exaconstit_btcb_$arm"
done

echo
echo "== did the rewrite actually fire? =="
# Counts are on the UNOPTIMIZED .ll, before clang folds the comparison chain
# into vector compares; after -O2 the 15 become 2 vector + 3 scalar.
printf '  rw   : fcmp=%s  calls_sym=%s\n' \
  "$(grep -c 'fcmp oeq' btcb_rw.ll || true)" \
  "$(grep -c 'call double @exa_btcb_sym' btcb_rw.ll || true)"
printf '  base : fcmp=%s  calls_sym=%s   (both must be 0)\n' \
  "$(grep -c 'fcmp oeq' btcb_base.ll || true)" \
  "$(grep -c 'call double @exa_btcb_sym' btcb_base.ll || true)"

# The strongest check, and it must run on the fixture OBJECT, not the linked
# executable -- after linking both kernels are defined, so `nm -u` on the binary
# shows only libc. The base arm's .ll still DECLARES exa_btcb_sym (every
# tessera.define becomes an llvm.func regardless of the rewrite), but an
# uncalled declaration emits no relocation, so it must not appear here.
printf '  btcb_base.o needs : %s\n' \
  "$(nm -u btcb_base.o | grep exa_btcb | tr -s ' ' | tr '\n' ' ')"
printf '  btcb_rw.o   needs : %s\n' \
  "$(nm -u btcb_rw.o | grep exa_btcb | tr -s ' ' | tr '\n' ' ')"
echo "  expected: base needs exa_btcb only; rw needs exa_btcb AND exa_btcb_sym."

if [ "${1:-}" = "--verify-ir" ]; then
  echo
  echo "== optimized guard shape (rw) =="
  $CC $CFLAGS -S -emit-llvm btcb_rw.ll -o btcb_rw_opt.ll
  grep -E 'fcmp (oeq|une)|br i1' btcb_rw_opt.ll | head -20
fi
