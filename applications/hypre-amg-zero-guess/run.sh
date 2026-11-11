#!/usr/bin/env bash
#
# Runs AMG-PCG problem 1 (two sizes) and the time-dependent problem 2 for every
# arm, pinned to CPU, best of 3 by the solve phase's CPU time; prints the
# iterations and final relative residual, which must match across arms.
# Writes results/<date>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
{
uptime
for p in "1 -n 80 80 80" "1 -n 120 120 120" "2 -n 60 60 60"; do
  for arm in gxx rcbase tessera manual; do
    best=999
    for r in 1 2 3; do
      o=$(cd build && taskset -c $CPU ./amg_$arm -problem $p 2>&1)
      s=$(echo "$o" | grep -A4 "Solve Time\|Solve:" | grep -m1 "cpu clock time" | awk '{print $5}')
      awk -v a=$s -v b=$best 'BEGIN{exit !(a<b)}' && best=$s
    done
    it=$(echo "$o" | grep -m1 "Iterations" | sed 's/.*= *//')
    res=$(echo "$o" | grep -m1 "Final Relative Residual" | awk '{print $NF}')
    printf 'problem %-18s %-8s solve cpu %8.3f s   iterations %s   residual %s\n' "$p" "$arm" "$best" "$it" "$res"
  done
done
} 2>&1 | tee "results/$(date +%F).txt"
