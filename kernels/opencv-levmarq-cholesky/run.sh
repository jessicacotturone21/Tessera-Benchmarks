#!/usr/bin/env bash
#
# Times OpenCV's Levenberg-Marquardt optimizer end to end (src/lm.cpp: n
# unknowns, 2n residuals, with and without geodesic acceleration) for every
# arm, pinned to CPU, and prints sum(x) so the solutions can be compared; then
# the solve microbenchmarks (src/micro.cpp) for gxx and tessera. Each lm run
# reports its best of 3 optimizations; RUNS such runs per arm, arms
# interleaved, median [min, max] (env.sh). Writes results/<date>_<time>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
export OMP_NUM_THREADS=1
ARMS=(gxx rcbase tessera manual)
{
tessera_header
for n in 6 20 50 160 400; do
  for geo in 0 1; do
    declare -A T=() LINE=()
    for ((r = 1; r <= RUNS; r++)); do
      tessera_wait_quiet
      for arm in "${ARMS[@]}"; do
        line=$(taskset -c $CPU build/lm_$arm $n $geo)
        t=$(sed 's/.* \([0-9.]*\) ms .*/\1/' <<< "$line")
        T[$arm]+="$t "; LINE[$arm]=$line
        echo "raw n=$n geodesic=$geo run $r $arm $t ms"
      done
    done
    for arm in "${ARMS[@]}"; do
      printf 'n=%-4s geodesic=%s %-8s %-30s %s\n' "$n" "$geo" "$arm" "$(tessera_median <<< "${T[$arm]}") ms" \
        "$(sed 's/.* ms  //' <<< "${LINE[$arm]}")"
    done
  done
done
tessera_wait_quiet
for arm in gxx tessera; do echo "== micro, $arm"; taskset -c $CPU build/micro_$arm; done
} 2>&1 | tee "results/$(date +%F_%H%M%S).txt"
