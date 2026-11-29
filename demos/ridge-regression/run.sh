#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [n ...]      defaults: 5 runs, n = 500 1000 2000
#
# 1 thread, pinned to CPU $CPU. Times are the program's own, of forming the
# system and of solving it; the table is medians. Raw runs and the summary go
# to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

RUNS="${1:-$RUNS}"
shift || true
SIZES=("$@")
[[ ${#SIZES[@]} -gt 0 ]] || SIZES=(500 1000 2000)
ARMS=(rcbase tessera manual)
for arm in "${ARMS[@]}"; do [[ -x build/ridge_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

echo "== timing: $RUNS runs of n = ${SIZES[*]} =="
mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for n in "${SIZES[@]}"; do
  tessera_wait_quiet | tee -a "$RAW"
  for arm in "${ARMS[@]}"; do
    out=$(OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" "build/ridge_$arm" "$n" "$RUNS")
    echo "$out" | grep -v residual | sed "s/^/$arm /" | tee -a "$RAW"   # arm n form_s solve_s
    echo "  $arm n=$n $(echo "$out" | grep residual)"
  done
done

echo
echo "== median seconds ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
form, solve = collections.defaultdict(list), collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    arm, n, f, s = line.split()
    form[(int(n), arm)].append(float(f)); solve[(int(n), arm)].append(float(s))
med = lambda d, k: statistics.median(d[k])
print(f"{'n':>5} {'form':>8} {'solve LU':>9} {'tessera':>8} {'manual':>8} {'solve x':>8} {'total x':>8}")
for n in sorted({n for n, _ in solve}):
    f = med(form, (n, "rcbase"))
    lu, ts, mc = (med(solve, (n, a)) for a in ("rcbase", "tessera", "manual"))
    ft = med(form, (n, "tessera"))
    print(f"{n:>5} {f:>8.4f} {lu:>9.4f} {ts:>8.4f} {mc:>8.4f} {lu / ts:>7.2f}x {(f + lu) / (ft + ts):>7.2f}x")
EOF
