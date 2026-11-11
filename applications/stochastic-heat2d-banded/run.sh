#!/usr/bin/env bash
#
# Times every arm (best of 3, pinned to CPU from env.sh, 1 BLAS thread) and
# compares their outputs; writes results/<date>.txt.
#
# 1. Burkardt's stochastic_heat2d test program as shipped: test01 (one solve)
#    and test02 (441 solves, a 21 x 21 sweep of two diffusivity coefficients),
#    n = 441 unknowns, bandwidth 21 below and above the diagonal. Each arm runs
#    in its own directory (the program writes its data files into the current
#    one); time is the whole program.
# 2. Outputs: the program's printed means and its data files, and every
#    solution at full precision (the _dump binaries), against gxx.
# 3. The derived microbenchmark (one matrix, many right-hand sides) at three
#    grid sizes: per-solve time with the check every call (tessera), the check
#    hoisted (hoist), and no check (manual); and the control, where the loop
#    writes outside the band, whose checksum must match rcbase_change's.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p results
out=results/$(date +%F).txt
{
uptime
echo "== stochastic_heat2d_prb, whole program, best of 3 (s)"
for arm in gxx rcbase tessera split manual; do
  mkdir -p "build/run_$arm"
  best=""
  for r in 1 2 3; do
    t0=$(date +%s.%N)
    (cd "build/run_$arm" && taskset -c "$CPU" "../sh_$arm" > stdout.txt)
    t=$(echo "$(date +%s.%N) - $t0" | bc)
    if [[ -z $best ]] || (( $(echo "$t < $best" | bc) )); then best=$t; fi
  done
  printf '%-8s %.3f\n' "$arm" "$best"
done
echo "== outputs against gxx"
for arm in rcbase tessera split manual; do
  printed=$(diff <(grep -E 'Mean value|U_Mean_Max' build/run_gxx/stdout.txt) \
                 <(grep -E 'Mean value|U_Mean_Max' "build/run_$arm/stdout.txt") > /dev/null && echo same || echo DIFFERENT)
  umean=$(cmp -s build/run_gxx/umean_data.txt "build/run_$arm/umean_data.txt" && echo same || echo DIFFERENT)
  sol=$(diff build/run_gxx/solution_data.txt "build/run_$arm/solution_data.txt" | grep -c '^<')
  echo "$arm: printed means $printed, umean_data.txt $umean, solution_data.txt lines differing: $sol"
done
for arm in gxx rcbase tessera split manual; do
  (cd "build/run_$arm" && DUMP_FILE=u.bin "../sh_${arm}_dump" > /dev/null)
done
python3 - <<'PY'
import array
def load(arm):
    return array.array('d', open('build/run_%s/u.bin' % arm, 'rb').read())
ref = load('gxx')
n, m = 441, max(abs(x) for x in ref)
print('solutions compared: %d (%d values), max |u| %.3g' % (len(ref) // n, len(ref), m))
for arm in ('rcbase', 'tessera', 'split', 'manual'):
    u = load(arm)
    assert len(u) == len(ref)
    d = max(abs(a - b) for a, b in zip(ref, u))
    print('%-8s max |u - u_gxx| %.2e  (relative to max |u|: %.2e)' % (arm, d, d / m))
PY
echo "== derived: one matrix, many right-hand sides; best of 3 per-solve time (us)"
for size in "11 2000" "21 441" "41 40"; do
  for arm in rcbase tessera hoist manual; do
    best=""
    for r in 1 2 3; do
      line=$(taskset -c "$CPU" "build/rhs_$arm" $size)
      t=$(echo "$line" | sed 's/.*per-solve \([0-9.]*\) us.*/\1/')
      if [[ -z $best ]] || (( $(echo "$t < $best" | bc) )); then best=$t; keep=$line; fi
    done
    printf '%-8s %s\n' "$arm" "$keep"
  done
done
echo "== control: the loop writes outside the band (nx 21, 100 solves)"
for arm in rcbase_change hoist_change hoist; do
  printf '%-14s %s\n' "$arm" "$(taskset -c "$CPU" "build/rhs_$arm" 21 100)"
done
} 2>&1 | tee "$out"
