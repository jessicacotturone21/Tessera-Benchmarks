#!/usr/bin/env bash
#
# Times every arm, best of 3 runs pinned to CPU, and prints what each found so
# the outputs can be compared:
#   1. the MCC detector end to end (src/mcc_bench.cpp: CCheckerDetector::process
#      on OpenCV's test image, best of 10 calls per run; the Wiener filter in it
#      makes two 5x5 box filter2D calls on a 1944x1000 8-bit image per call);
#   2. a loop over frames with one fixed kernel (src/frames.cpp), for a box, an
#      exactly rank-1 and a general 5x5 kernel, on many small and a few large
#      frames: the output checksum must match rcbase's;
#   3. the cost of the kernel check itself (src/check_cost.cpp).
# Writes results/<date>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
export OMP_NUM_THREADS=1
best3() {  # best3 <cmd...>: the run with the lowest first "best X" of 3
  local out b best= line
  for i in 1 2 3; do
    out=$(taskset -c $CPU "$@")
    b=$(sed -n 's/.*best \([0-9.]*\).*/\1/p' <<< "$out" | head -1)
    if [[ -z $best ]] || python3 -c "import sys; sys.exit(not $b < $best)"; then best=$b; line=$out; fi
  done
  echo "$line"
}
{
uptime
echo "== MCC detector, process() on mcc_ccm_test (900x463, resized to 1944x1000 inside)"
for arm in gxx rcbase tessera memo manual; do
  echo "$arm: $(best3 build/mcc_$arm data/mcc_ccm_test.bgr 900 463 10)"
done
echo "== frames loop, one 5x5 kernel"
for kind in box rank1 general; do
  for size in "64 64 2000" "1944 1000 20"; do
    for arm in gxx rcbase tessera memo split; do
      echo "$arm: $(best3 build/frames_$arm $kind 5 $size 3)"
    done
  done
done
echo "== kernel check cost"
taskset -c $CPU build/check_cost
uptime
} 2>&1 | tee "results/$(date +%F).txt"
