#!/usr/bin/env bash
#
# Times `dot -Kneato -v -Tplain <graph>` for every arm (best of 3, pinned to
# CPU) and reports the whole run and neato's own "Calculating shortest paths"
# timer (where dijkstra_f runs). Inputs are graphs from Graphviz's tests/graphs:
#   b100, b103, root  with -Elen=1.5: every edge the same length (the rule's case)
#   ER                as shipped: every edge len=1.00 or the default 1 (tiny)
#   Heawood           as shipped: lengths 2.5 and 1 (the check fails; Dijkstra)
#   b100              with no len (neato already uses BFS; the rule never runs)
# Every -Tplain output (node positions, edge routes) is compared byte for byte
# with rcbase's (same compiler) and gxx's. Then build/apsp_micro times the
# length check per call and amortized, on the same graphs with uniform
# lengths and with one length changed. Writes results/<date>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${TESSERA_ENV:-$HERE/../../env.sh}"
cd "$HERE"
GV=${GRAPHVIZ_DIR:-$ROOT/graphviz}
T=$GV/tests/graphs
ARMS=(gxx rcbase tessera tessera-hoist tessera-hoist-norestrict manual)
mkdir -p results build/out
{
uptime
echo "Graphviz $(git -C "$GV" rev-parse HEAD); CPU $CPU"
while read -r name file flags; do
  [[ $flags == - ]] && flags=
  for arm in "${ARMS[@]}"; do
    best=999 apsp=999
    for r in 1 2 3; do
      /usr/bin/time -f %e -o build/time.txt taskset -c "$CPU" "build/dot_$arm" -Kneato -v $flags -Tplain \
        "$T/$file" -o "build/out/$name.$arm.plain" 2> build/verbose.txt
      t=$(cat build/time.txt); awk -v a="$t" -v b="$best" 'BEGIN{exit !(a<b)}' && best=$t
      s=$(sed -n 's/^Calculating shortest paths: \([0-9.]*\) sec/\1/p' build/verbose.txt)
      [[ -n $s ]] && awk -v a="$s" -v b="$apsp" 'BEGIN{exit !(a<b)}' && apsp=$s
    done
    [[ $apsp == 999 ]] && apsp=-
    vs_rc=-  # gxx runs first, before rcbase's output exists
    [[ $arm != gxx ]] && vs_rc=$(cmp -s "build/out/$name.rcbase.plain" "build/out/$name.$arm.plain" && echo same || echo DIFFERS)
    vs_gxx=$(cmp -s "build/out/$name.gxx.plain" "build/out/$name.$arm.plain" && echo same || echo DIFFERS)
    printf '%-14s %-25s total %6.2f s  shortest paths %5s s  output vs rcbase: %-7s vs gxx: %s\n' \
      "$name" "$arm" "$best" "$apsp" "$vs_rc" "$vs_gxx"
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
echo "check cost (src/apsp_micro.c; seconds for all sources, best of 3; w = 1.5):"
for file in b100.gv b103.gv root.gv; do
  for kind in uniform mixed; do
    taskset -c "$CPU" build/apsp_micro "$T/$file" 1.5 100000 $([[ $kind == mixed ]] && echo mixed)
  done
done
uptime
} 2>&1 | tee "results/$(date +%F).txt"
