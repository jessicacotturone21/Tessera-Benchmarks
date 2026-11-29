#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [n ...]     defaults: 5 runs, n = 1e3 1e4 1e5 1e6
#
# Each run makes $QUERIES lookups (default 2000) and times them alone, not the
# deduplicate. 1 thread, pinned to CPU $CPU. The table is medians, in ns per lookup;
# every arm must count the same hits. Raw runs go to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

RUNS="${1:-$RUNS}"
shift || true
SIZES=("$@")
[[ ${#SIZES[@]} -gt 0 ]] || SIZES=(1000 10000 100000 1000000)
QUERIES="${QUERIES:-2000}"
ARMS=(rcbase tessera manual)
for arm in "${ARMS[@]}"; do [[ -x build/lookup_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

echo "== timing: $RUNS runs of n = ${SIZES[*]}, $QUERIES lookups each =="
mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for n in "${SIZES[@]}"; do
  tessera_wait_quiet | tee -a "$RAW"
  for arm in "${ARMS[@]}"; do
    taskset -c "$CPU" "build/lookup_$arm" "$n" "$QUERIES" "$RUNS" |
      sed "s/^/$arm /" | tee -a "$RAW"   # arm n seconds_per_lookup hits
  done
done

echo
echo "== median ns per lookup ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
t, hits = collections.defaultdict(list), collections.defaultdict(set)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    arm, n, s, h = line.split()
    t[(int(n), arm)].append(float(s) * 1e9)
    hits[int(n)].add(h)
med = lambda k: statistics.median(t[k])
print(f"{'n':>8} {'linear':>10} {'tessera':>9} {'manual':>9} {'speedup':>8}  hits")
for n in sorted(hits):
    lin, ts, mc = (med((n, a)) for a in ("rcbase", "tessera", "manual"))
    agree = "same" if len(hits[n]) == 1 else "DIFFER " + " ".join(sorted(hits[n]))
    print(f"{n:>8} {lin:>10.1f} {ts:>9.1f} {mc:>9.1f} {lin / ts:>7.1f}x  {agree}")
EOF
