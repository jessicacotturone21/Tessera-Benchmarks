#!/usr/bin/env bash
#
# Times `convert in.miff <op> out` for every arm (best of 3, pinned to CPU) on
# a 1600x1200 plasma image, for emboss (the sparse kernel) and two dense
# convolutions (where the helper must keep the dense loop), and checks every
# output byte for byte against gxx's (raw 16-bit RGBA: MIFF headers carry
# dates). Writes results/<date>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
[[ -f build/in.miff ]] || build/convert_gxx -size 1600x1200 -seed 7 plasma:fractal build/in.miff 2>/dev/null
{
uptime
for op in "-emboss 31" "-edge 15" "-blur 0x6"; do
  for arm in gxx rcbase tessera manual; do
    best=999
    for r in 1 2 3; do
      /usr/bin/time -f %e -o build/time.txt taskset -c $CPU build/convert_$arm build/in.miff $op -depth 16 \
        "build/out_$arm.rgba" 2>/dev/null
      t=$(cat build/time.txt); awk -v a=$t -v b=$best 'BEGIN{exit !(a<b)}' && best=$t
    done
    same=$(cmp -s build/out_gxx.rgba "build/out_$arm.rgba" && echo identical || echo DIFFERS)
    printf '%-10s %-8s %7.2f s   output vs gxx: %s\n' "$op" "$arm" "$best" "$same"
  done
done
} 2>&1 | tee "results/$(date +%F).txt"
