#!/usr/bin/env bash
#
# Runs AMG-PCG problem 1 (two sizes) and the time-dependent problem 2 for every
# arm, pinned to CPU, timed by the solve phase's CPU time; prints the
# iterations and final relative residual, which must match across arms.
# RUNS runs per arm (env.sh: default 5, arms interleaved, median [min, max]).
# Writes results/<date>_<time>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
ARMS=(gxx rcbase tessera manual)
{
tessera_header
for p in "1 -n 80 80 80" "1 -n 120 120 120" "2 -n 60 60 60"; do
  declare -A T=() IT=() RES=()
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet
    for arm in "${ARMS[@]}"; do
      o=$(cd build && taskset -c $CPU ./amg_$arm -problem $p 2>&1)
      s=$(echo "$o" | grep -A4 "Solve Time\|Solve:" | grep -m1 "cpu clock time" | awk '{print $5}')
      T[$arm]+="$s "
      IT[$arm]=$(echo "$o" | grep -m1 "Iterations" | sed 's/.*= *//')
      RES[$arm]=$(echo "$o" | grep -m1 "Final Relative Residual" | awk '{print $NF}')
      echo "raw problem $p run $r $arm solve_cpu $s"
    done
  done
  for arm in "${ARMS[@]}"; do
    printf 'problem %-18s %-8s solve cpu %-28s iterations %s   residual %s\n' "$p" "$arm" \
      "$(tessera_median <<< "${T[$arm]}") s" "${IT[$arm]}" "${RES[$arm]}"
  done
done
} 2>&1 | tee "results/$(date +%F_%H%M%S).txt"
