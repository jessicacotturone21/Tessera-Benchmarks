#!/usr/bin/env bash
#
# Times every arm (best of 3, pinned to CPU from env.sh) on symmetric densities,
# where the rule fires, and non-symmetric ones (the control, where A != B), at
# 1 BLAS thread; with THREADS="1 8", also at 8, pinned to the 8 cores from CPU
# (only meaningful when those cores are idle). Then compares K across arms.
# Writes results/<date>.txt.
#
# Each run prints the time for all auxiliary blocks ("total": both transforms
# and the K product) and the time in the K product alone.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
mkdir -p results
out=results/$(date +%F).txt
{
uptime
for threads in ${THREADS:-1}; do
  export OPENBLAS_NUM_THREADS=$threads OMP_NUM_THREADS=$threads
  cores=$([ $threads = 1 ] && echo $CPU || echo $CPU-$((CPU + 7)))
  sizes=("500 50 100 4" "1000 100 100 2" "2000 100 100 1")
  [ $threads = 8 ] && sizes=("1000 100 100 2" "2000 100 100 1")
  for s in "${sizes[@]}"; do
    for sym in 1 0; do
      for arm in gxx rcbase tessera manual; do
        best=""
        for r in 1 2 3; do
          line=$(taskset -c $cores build/kbuild_$arm $s $sym)
          k=$(echo "$line" | sed 's/.*K-product \([0-9.]*\) s.*/\1/')
          if [ -z "$best" ] || awk "BEGIN{exit !($k < $(echo "$best" | sed 's/.*K-product \([0-9.]*\) s.*/\1/'))}"; then best=$line; fi
        done
        echo "threads=$threads $arm: $best"
      done
    done
  done
done
echo "== K across arms (1000 100 100 2), max |difference| from rcbase"
export OPENBLAS_NUM_THREADS=1
for sym in 1 0; do
  for arm in rcbase tessera manual gxx; do build/kbuild_$arm 1000 100 100 2 $sym build/K_${arm}_$sym.bin > /dev/null; done
  python3 - $sym <<'PY'
import sys, array
sym = sys.argv[1]
ref = array.array('d', open('build/K_rcbase_%s.bin' % sym, 'rb').read())
m = max(abs(x) for x in ref)
for arm in ('tessera', 'manual', 'gxx'):
    k = array.array('d', open('build/K_%s_%s.bin' % (arm, sym), 'rb').read())
    d = max(abs(a - b) for a, b in zip(ref, k))
    print('sym=%s %-8s max |K - K_rcbase| %.2e (max |K| %.2e)' % (sym, arm, d, m))
PY
done
} 2>&1 | tee "$out"
