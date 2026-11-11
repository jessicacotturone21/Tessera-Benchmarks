#!/usr/bin/env bash
#
# Builds six `dot` programs into build/ from setup.sh's Graphviz tree, which
# differ only in lib/neatogen/stress.c (whose all-pairs loop calls dijkstra_f
# once per vertex when edges have a `len`):
#
#   gxx            the tree's own dot (gcc, LTO)
#   rcbase         stress.c through reactant-clang and the Tessera passes,
#                  src/graph_bfs_tessera.h injected but off (the control)
#   tessera        -DTESSERA_GRAPH_BFS=1: every dijkstra_f goes to a helper
#                  that checks the lengths (O(edges)) and runs BFS if they are
#                  all equal, else the original
#   tessera-hoist  -DTESSERA_GRAPH_BFS=2 with tessera-hoist-invariant added
#                  after tessera-apply-pdl, on stress.c with
#                  src/stress.restrict.patch (one word: `restrict` on the
#                  loop's graph parameter): the check leaves the loop
#   tessera-hoist-norestrict
#                  the same on stress.c as shipped: the pass must keep the
#                  check in the loop (it can't rule out that the loop's stores
#                  reach the graph); checked, then timed like tessera
#   manual         stress.c with src/stress.manual.patch (check once, BFS in
#                  the loop), gcc with the tree's flags
#
# and build/apsp_micro (src/apsp_micro.c), which times the check per call and
# amortized against the searches.
#
# Each arm links the tree's objects and libraries with its own stress object
# placed first; the tree is not modified.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${TESSERA_ENV:-$HERE/../../env.sh}"
cd "$HERE"
GV=${GRAPHVIZ_DIR:-$ROOT/graphviz}
GVB=${GRAPHVIZ_BUILD:-$GV/build}
require "Graphviz build (run setup.sh)" "$GVB/cmd/dot/dot"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
FLAGS=(-DDIGCOLA -DIPSEPCOLA -DNEATOGEN_EXPORTS=1 -DORTHO -DSFDP -I"$GVB" -I"$GV/lib" -I"$GV/lib/cdt"
       -I"$GV/lib/cgraph" -I"$GV/lib/common" -I"$GV/lib/gvc" -I"$GV/lib/pack" -I"$GV/lib/pathplan"
       -O3 -DNDEBUG -fPIC -std=gnu17)
mkdir -p build
# The tree's link line for dot, with <object> first and LTO held to 4 jobs.
LINK=$(cd "$GVB" && ninja -t commands cmd/dot/dot | tail -1)
link() {  # link <arm> <stress object>
  local cmd=${LINK//-flto=auto/-flto=4}
  cmd=${cmd/ -o cmd\/dot\/dot / $(realpath "$2") -o $HERE/build/dot_$1 }
  (cd "$GVB" && eval "$cmd")
  echo "  built build/dot_$1"
}
cp "$GVB/cmd/dot/dot" build/dot_gxx
echo "  built build/dot_gxx"

# Runs ENZYMEXLA_OPT with tessera-hoist-invariant inserted after
# tessera-apply-pdl, so tessera_replay can be reused unchanged.
cat > build/opt-hoist.sh <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do args+=("\${a/tessera-apply-pdl,/tessera-apply-pdl,tessera-hoist-invariant,}"); done
exec "$ENZYMEXLA_OPT" "\${args[@]}"
EOF
chmod +x build/opt-hoist.sh

cp "$GV/lib/neatogen/stress.c" build/stress.restrict.c
(cd build && patch -s stress.restrict.c < "$HERE/src/stress.restrict.patch")
cp "$GV/lib/neatogen/stress.c" build/stress.manual.c
(cd build && patch -s stress.manual.c < "$HERE/src/stress.manual.patch")

replay() {  # replay <arm> <source> <opt> <defines...>
  local arm=$1 src=$2 opt=$3; shift 3
  ENZYMEXLA_OPT=$opt tessera_replay "build/stress_$arm" "$src" "${FLAGS[@]}" \
    -include "$HERE/src/graph_bfs_tessera.h" "$@" -- -O3 -fPIC
  link "$arm" "build/stress_$arm.o"
}
replay rcbase "$GV/lib/neatogen/stress.c" "$ENZYMEXLA_OPT"
replay tessera "$GV/lib/neatogen/stress.c" "$ENZYMEXLA_OPT" -DTESSERA_GRAPH_BFS=1
replay tessera-hoist build/stress.restrict.c "$HERE/build/opt-hoist.sh" -DTESSERA_GRAPH_BFS=2
replay tessera-hoist-norestrict "$GV/lib/neatogen/stress.c" "$HERE/build/opt-hoist.sh" -DTESSERA_GRAPH_BFS=2
gcc "${FLAGS[@]}" -flto=auto -fno-fat-lto-objects -c build/stress.manual.c -o build/stress_manual.o
link manual build/stress_manual.o
# The check-cost microbenchmark: the header's helpers, compiled by gcc and
# called directly, against the tree's dijkstra_f.
gcc "${FLAGS[@]}" -flto=4 -Wno-attributes -Wno-unknown-pragmas -Isrc src/apsp_micro.c -o build/apsp_micro \
  "$GVB"/lib/{neatogen/libneatogen,common/libcommon,cgraph/libcgraph,cdt/libcdt,util/libutil}.a -lm
echo "  built build/apsp_micro"

# Evidence. The rule: no direct dijkstra_f call left (only the address the
# fallback pointer holds). The hoist: IR right after tessera-hoist-invariant,
# compute_weighted_apsp_packed's body, where the check must come before the
# loop with the restrict patch and inside it without.
for arm in rcbase tessera tessera-hoist tessera-hoist-norestrict; do
  f=build/stress_$arm.final.mlir
  printf '  %-25s dijkstra_f calls %s, helper calls %s\n' "$arm" \
    "$(grep -c 'llvm.call.*@dijkstra_f(' "$f" || true)" \
    "$(grep -c 'llvm.call @tl_sssp_checked\|llvm.call @tl_sssp_given_length' "$f" || true)"
done
grep -q 'llvm.call @tl_sssp_checked' build/stress_tessera.final.mlir || { echo "the per-call rule did not fire" >&2; exit 1; }
for arm in tessera-hoist tessera-hoist-norestrict; do
  p=$(cat "build/stress_$arm.pipeline.txt")
  "$ENZYMEXLA_OPT" "build/stress_$arm.imported.mlir" -o "build/stress_$arm.hoisted.mlir" \
    --pass-pipeline="builtin.module(${p%%tessera-apply-pdl*}tessera-apply-pdl,tessera-hoist-invariant)" 2>/dev/null
  awk '/llvm.func .*@compute_weighted_apsp_packed\(/,/cf.switch/' "build/stress_$arm.hoisted.mlir" |
    grep -E 'affine.for|tessera.call @tl\.' > "build/stress_$arm.hoist-evidence.txt"
  first=$(grep -m1 -oE 'affine.for|tl.uniform_length' "build/stress_$arm.hoist-evidence.txt")
  echo "  $arm: first in the APSP function is $first"
  if [[ $arm == tessera-hoist ]]; then
    [[ $first == tl.uniform_length ]] || { echo "the check was not hoisted" >&2; exit 1; }
  else
    [[ $first == affine.for ]] || { echo "the check was hoisted without restrict" >&2; exit 1; }
  fi
done
