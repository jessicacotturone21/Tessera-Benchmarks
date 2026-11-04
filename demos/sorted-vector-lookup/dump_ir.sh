#!/usr/bin/env bash
#
# Dumps the IR around the passes of the MLIR pipeline, for one arm of
# application.cpp.
#
#   ./dump_ir.sh [arm] [pass ...]     arm: rcbase, tessera (default), manual
#
# With no pass named, dumps the IR after every pass. With passes named, dumps it
# before and after those only, for example:
#
#   ./dump_ir.sh tessera tessera-apply-pdl
#
# The plugin cannot print the IR per pass, so this compiles once with
# DEBUG_REACTANT to capture the imported module and the pipeline, then replays
# them with enzymexlamlir-opt. It fails if the replay's final module differs from
# the compile's, as it will if enzymexlamlir-opt and the plugin were built from
# different Enzyme-JaX sources.
#
# Writes to build/ir/<arm>/:
#   passes.log     the dumps; grep -n 'IR Dump' for an index
#   debug.log      the compile's DEBUG_REACTANT output
#   imported.mlir  the module the pipeline starts from
#   pipeline.txt   the pipeline
#   final.mlir     the replay's final module
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "reactant-clang" "${RC[0]}"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
declare -A DEFS=([rcbase]="" [tessera]="-DVEC_ENABLE_TESSERA_ANNOTATIONS" [manual]="-DMANUAL_BSEARCH")

ARM="${1:-tessera}"
shift || true
[[ -v "DEFS[$ARM]" ]] || { echo "unknown arm: $ARM (rcbase, tessera, manual)" >&2; exit 1; }
if [[ $# -gt 0 ]]; then
  PASSES="$(IFS=,; echo "$*")"
  PRINT=("--mlir-print-ir-before=$PASSES" "--mlir-print-ir-after=$PASSES")
else
  PRINT=(--mlir-print-ir-after-all)
fi

OUT="build/ir/$ARM"
mkdir -p "$OUT"

echo "== compile =="
DEBUG_REACTANT=1 DEBUG_REACTANT_IMPORTED_MLIR_MOD_PATH="$OUT/imported.mlir" \
  "${RC[@]}" -fno-exceptions -O2 -march=native -Isrc ${DEFS[$ARM]} -c src/application.cpp -o "$OUT/lookup.o" \
  > "$OUT/debug.log" 2>&1 || { tail -20 "$OUT/debug.log" >&2; exit 1; }
sed -n 's/^ passes to run: //p' "$OUT/debug.log" > "$OUT/pipeline.txt"

echo "== replay =="
"$ENZYMEXLA_OPT" "$OUT/imported.mlir" --mlir-disable-threading \
  --pass-pipeline="builtin.module($(cat "$OUT/pipeline.txt"))" "${PRINT[@]}" \
  -o "$OUT/final.mlir" 2> "$OUT/passes.log" || { tail -20 "$OUT/passes.log" >&2; exit 1; }

# debug.log has the final module between these two markers.
if ! diff -q <(awk '/^ final mlir mod: /{f=1; sub(/^ final mlir mod: /,"")} /^ final llvm:/{f=0} f' "$OUT/debug.log" | sed '/^$/d') \
             <(sed '/^$/d' "$OUT/final.mlir") > /dev/null; then
  echo "the replay's final module differs from the compile's: are enzymexlamlir-opt and the plugin from the same Enzyme-JaX?" >&2
  exit 1
fi

echo "  $(grep -c 'IR Dump' "$OUT/passes.log" || true) dumps in $OUT/passes.log; the replay matches the compile"
