#!/usr/bin/env bash
#
# Times `dot -Kneato -v -Tplain <graph>` for every arm (pinned to CPU; RUNS
# runs per arm, arms interleaved, median [min, max], as in env.sh) and reports the whole run and neato's own "Calculating shortest paths"
# timer (where dijkstra_f runs). Inputs are graphs from Graphviz's tests/graphs:
#   b100, b103, root  with -Elen=1.5: every edge the same length (the rule's case)
#   ER                as shipped: every edge len=1.00 or the default 1 (tiny)
#   Heawood           as shipped: lengths 2.5 and 1 (the check fails; Dijkstra)
#   b100              with no len (neato already uses BFS; the rule never runs)
# Every -Tplain output (node positions, edge routes) is compared byte for byte
# with rcbase's (same compiler) and gxx's. Then build/apsp_micro times the
# length check per call and amortized, on the same graphs with uniform
# lengths and with one length changed. Writes results/<date>_<time>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${TESSERA_ENV:-$HERE/../../env.sh}"
cd "$HERE"
GV=${GRAPHVIZ_DIR:-$ROOT/graphviz}
T=$GV/tests/graphs
ARMS=(gxx rcbase tessera tessera-hoist tessera-hoist-norestrict manual)
mkdir -p results build/out
{
tessera_header
echo "# Graphviz $(git -C "$GV" rev-parse HEAD)"
while read -r name file flags; do
  [[ $flags == - ]] && flags=
  declare -A TOT=() APSP=()
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet
    for arm in "${ARMS[@]}"; do
      /usr/bin/time -f %e -o build/time.txt taskset -c "$CPU" "build/dot_$arm" -Kneato -v $flags -Tplain \
        "$T/$file" -o "build/out/$name.$arm.plain" 2> build/verbose.txt
      t=$(cat build/time.txt)
      s=$(sed -n 's/^Calculating shortest paths: \([0-9.]*\) sec/\1/p' build/verbose.txt)
      TOT[$arm]+="$t "; APSP[$arm]+="$s "
      echo "raw $name run $r $arm total $t shortest_paths ${s:--}"
    done
  done
  for arm in "${ARMS[@]}"; do
    vs_rc=$(cmp -s "build/out/$name.rcbase.plain" "build/out/$name.$arm.plain" && echo same || echo DIFFERS)
    vs_gxx=$(cmp -s "build/out/$name.gxx.plain" "build/out/$name.$arm.plain" && echo same || echo DIFFERS)
    printf '%-14s %-25s total %-26s shortest paths %-26s output vs rcbase: %-7s vs gxx: %s\n' \
      "$name" "$arm" "$(tessera_median <<< "${TOT[$arm]}") s" "$(tessera_median <<< "${APSP[$arm]}") s" "$vs_rc" "$vs_gxx"
  done
done <<'EOF'
b100-len1.5 b100.gv -Elen=1.5
b103-len1.5 b103.gv -Elen=1.5
root-len1.5 root.gv -Elen=1.5
ER ER.gv -
Heawood Heawood.gv -
b100-nolen b100.gv -
EOF
echo
echo "check cost (src/apsp_micro.c; seconds for all sources, its own best of 3; w = 1.5):"
tessera_wait_quiet
for file in b100.gv b103.gv root.gv; do
  for kind in uniform mixed; do
    taskset -c "$CPU" build/apsp_micro "$T/$file" 1.5 100000 $([[ $kind == mixed ]] && echo mixed)
  done
done
echo "# load at end: $(cut -d' ' -f1-3 /proc/loadavg)"
} 2>&1 | tee "results/$(date +%F_%H%M%S).txt"
