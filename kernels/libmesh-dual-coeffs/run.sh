#!/usr/bin/env bash
#
# Time the arms built by build.sh.
#
#   ./run.sh [rounds] [seconds per element type]
#                                  defaults: 5 rounds, 0.5 s
#
# Arms are interleaved within each round so drift in machine load hits all
# alike. 1 thread, pinned to CPU $CPU (default 8). Each run prints, per element
# type, the median ns per compute_dual_shape_coeffs call of 5 batches; the
# table is the median of that over rounds.
#
# Before timing, checks that every arm's dual coefficients satisfy A C = D,
# and that annotated's are bit-identical to manual's (the same solve) and
# rcbase's to gxx's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE/build"

ROUNDS="${1:-$RUNS}"
SECONDS_PER="${2:-0.5}"
ARMS=(gxx rcbase annotated manual)

run() { local arm="$1"; shift; OMP_NUM_THREADS=1 taskset -c "$CPU" "./dual_coeffs_bench_$arm" "$@"; }

echo "== correctness =="
for arm in "${ARMS[@]}"; do run "$arm" 0.01 > "check_$arm.txt"; done
awk 'FNR > 1 && $5 > 1e-12 { print FILENAME ": " $1 " residual " $5; bad = 1 } END { exit bad }' check_*.txt \
  && echo "  A C = D to 1e-12 in every arm"
cols() { awk 'NR > 1 { print $1, $6 }' "check_$1.txt"; }
cmp -s <(cols annotated) <(cols manual) && echo "  annotated == manual, bit for bit" \
  || { echo "  annotated differs from manual:"; diff <(cols annotated) <(cols manual); exit 1; }
cmp -s <(cols rcbase) <(cols gxx) && echo "  rcbase == gxx, bit for bit" \
  || echo "  rcbase differs from gxx (different compilers; see check_*.txt)"

echo
echo "== solve only, libMesh lu_solve vs cholesky_solve (driver code, same in every arm) =="
run rcbase "$SECONDS_PER" solve | sed 's/^/  /'

echo
echo "== timing: $ROUNDS rounds, ${SECONDS_PER}s per element type per run =="
mkdir -p ../results
RAW="../results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for ((r = 1; r <= ROUNDS; r++)); do
  tessera_wait_quiet | tee -a "$RAW"
  for arm in "${ARMS[@]}"; do
    run "$arm" "$SECONDS_PER" | awk -v a="$arm" -v r="$r" 'NR > 1 { print $1, $2, a, r, $4 }' | tee -a "$RAW" > /dev/null
  done
  echo "  round $r done"
done

echo
echo "== median ns per call ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
t = collections.defaultdict(list); n = {}
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    elem, size, arm, _, ns = line.split()
    t[(elem, arm)].append(float(ns)); n[elem] = int(size)
print(f"{'elem':<6} {'n':>3} {'gxx':>9} {'rcbase':>9} {'annotated':>9} {'manual':>9}  {'rcbase/annot':>12} {'manual/annot':>12}")
for elem in n:
    g, b, a, m = (statistics.median(t[(elem, arm)]) for arm in ("gxx", "rcbase", "annotated", "manual"))
    print(f"{elem:<6} {n[elem]:>3} {g:>9.1f} {b:>9.1f} {a:>9.1f} {m:>9.1f}  {b / a:>11.2f}x {m / a:>11.2f}x")
EOF
