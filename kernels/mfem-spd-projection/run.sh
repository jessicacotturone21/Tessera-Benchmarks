#!/usr/bin/env bash
#
# Times the two arms built by build.sh, alternating them.
#
#   ./run.sh [rounds] [seconds per order]     defaults: 3 rounds, 1 s
#
# Each run prints, per element order p, ns per PositiveFiniteElement::Project
# call and sum|I|, which must agree across arms to roundoff. Pinned to CPU
# $CPU. The output goes to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

ROUNDS="${1:-$RUNS}"
SECONDS_PER="${2:-1}"
for arm in stock manual; do [[ -x build/spd_project_bench_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done
mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# spd_project_bench, $(date), CPU $CPU, $ROUNDS rounds, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
for ((r = 1; r <= ROUNDS; r++)); do
  tessera_wait_quiet | tee -a "$RAW"
  for arm in stock manual; do
    echo "== round $r $arm ==" | tee -a "$RAW"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" "build/spd_project_bench_$arm" "$SECONDS_PER" | tee -a "$RAW"
  done
done
