#!/usr/bin/env bash
#
# Times every arm pinned to CPU and prints what each found so the outputs can
# be compared:
#   1. the MCC detector end to end (src/mcc_bench.cpp: CCheckerDetector::process
#      on OpenCV's test image, best of 10 calls per run; the Wiener filter in it
#      makes two 5x5 box filter2D calls on a 1944x1000 8-bit image per call);
#   2. a loop over frames with one fixed kernel (src/frames.cpp, best of 3
#      passes per run), for a box, an exactly rank-1 and a general 5x5 kernel,
#      on many small and a few large frames: the output checksum must match
#      rcbase's;
#   3. the cost of the kernel check itself (src/check_cost.cpp).
# RUNS runs per arm, arms interleaved, median [min, max] of each run's "best"
# (env.sh). Writes results/<date>_<time>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
export OMP_NUM_THREADS=1
# measure <label> <arms> <cmd with ARM in place of the arm...>: RUNS interleaved
# runs; per arm, the median of the first "best X" and the last run's output.
measure() {
  local label=$1 arms=($2) r arm line t
  shift 2
  declare -A T=() LINE=()
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet
    for arm in "${arms[@]}"; do
      line=$(taskset -c $CPU "${@//ARM/$arm}")
      t=$(sed -n 's/.*best \([0-9.]*\).*/\1/p' <<< "$line" | head -1)
      T[$arm]+="$t "; LINE[$arm]=$line
      echo "raw $label run $r $arm $t"
    done
  done
  for arm in "${arms[@]}"; do
    printf '%-26s %-8s median %-26s %s\n' "$label" "$arm" "$(tessera_median <<< "${T[$arm]}")" "${LINE[$arm]}"
  done
}
{
tessera_header
echo "== MCC detector, process() on mcc_ccm_test (900x463, resized to 1944x1000 inside); ms"
measure mcc "gxx rcbase tessera memo manual" build/mcc_ARM data/mcc_ccm_test.bgr 900 463 10
echo "== frames loop, one 5x5 kernel; us/frame"
for kind in box rank1 general; do
  for size in "64 64 2000" "1944 1000 20"; do
    measure "$kind ${size// /x}" "gxx rcbase tessera memo split" build/frames_ARM $kind 5 $size 3
  done
done
echo "== kernel check cost"
tessera_wait_quiet
taskset -c $CPU build/check_cost
echo "# load at end: $(cut -d' ' -f1-3 /proc/loadavg)"
} 2>&1 | tee "results/$(date +%F_%H%M%S).txt"
