#!/usr/bin/env bash
#
# Times OpenCV's Levenberg-Marquardt optimizer end to end (src/lm.cpp: n
# unknowns, 2n residuals, with and without geodesic acceleration) for every
# arm, best of 3 pinned to CPU, and prints sum(x) so the solutions can be
# compared; then the solve microbenchmarks (src/micro.cpp) for gxx and
# tessera. Writes results/<date>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
export OMP_NUM_THREADS=1
{
uptime
for n in 6 20 50 160 400; do
  for geo in 0 1; do
    for arm in gxx rcbase tessera manual; do
      echo "$arm: $(taskset -c $CPU build/lm_$arm $n $geo)"
    done
  done
done
for arm in gxx tessera; do echo "== micro, $arm"; taskset -c $CPU build/micro_$arm; done
} 2>&1 | tee "results/$(date +%F).txt"
