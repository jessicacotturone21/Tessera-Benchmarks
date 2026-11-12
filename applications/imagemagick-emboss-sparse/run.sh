#!/usr/bin/env bash
#
# Times `convert in.miff <op> out` for every arm (pinned to CPU) on a
# 1600x1200 plasma image, for emboss (the sparse kernel) and two dense
# convolutions (where the helper must keep the dense loop), and checks every
# output byte for byte against gxx's (raw 16-bit RGBA: MIFF headers carry
# dates). RUNS runs per arm (env.sh: default 5, arms interleaved, median
# [min, max]). Writes results/<date>_<time>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
ARMS=(gxx rcbase tessera manual)
[[ -f build/in.miff ]] || build/convert_gxx -size 1600x1200 -seed 7 plasma:fractal build/in.miff 2>/dev/null
{
tessera_header
for op in "-emboss 31" "-edge 15" "-blur 0x6"; do
  declare -A T=()
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet
    for arm in "${ARMS[@]}"; do
      /usr/bin/time -f %e -o build/time.txt taskset -c $CPU build/convert_$arm build/in.miff $op -depth 16 \
        "build/out_$arm.rgba" 2>/dev/null
      T[$arm]+="$(cat build/time.txt) "
      echo "raw $op run $r $arm $(cat build/time.txt)"
    done
  done
  for arm in "${ARMS[@]}"; do
    same=$(cmp -s build/out_gxx.rgba "build/out_$arm.rgba" && echo identical || echo DIFFERS)
    printf '%-10s %-8s %-28s output vs gxx: %s\n' "$op" "$arm" "$(tessera_median <<< "${T[$arm]}") s" "$same"
  done
done
} 2>&1 | tee "results/$(date +%F_%H%M%S).txt"
