#!/usr/bin/env bash
#
# gawk -M, x^y, with the rule in MPFR's header:
#
#   if mpfr.nan_p(y) == 0 && mpfr.cmp_d(y, 0.5) == 0 && mpfr.signbit(x) == 0,
#      mpfr.pow(rop, x, y, rnd) -> mpfr.sqrt(rop, x, rnd)
#
#   ./run.sh [runs] [prec ...]    defaults: 5 runs, 53 256 1024
#
# Arms (built by build.sh):
#   rcbase   the pow call as written
#   tessera  the rule applied
#
# Workloads, 200k terms each:
#   half     s += i^0.5    the guard holds: sqrt
#   quarter  s += i^0.25   the guard fails: pow, plus the cost of the check
#
# 1 thread, pinned to CPU $CPU (default 8). Wall time of the whole gawk run.
# Output of the two arms is checked to be identical first.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE/build"

RUNS="${1:-$RUNS}"
shift || true
PRECS=("$@")
[[ ${#PRECS[@]} -gt 0 ]] || PRECS=(53 256 1024)
ARMS=(rcbase tessera)
declare -A PROG=(
  [half]='BEGIN{for(i=1.5;i<=200000;i++) s+=i^0.5; printf "%.60g\n", s}'
  [quarter]='BEGIN{for(i=1.5;i<=200000;i++) s+=i^0.25; printf "%.60g\n", s}'
)
WORKLOADS=(half quarter)

echo "== same output =="
for p in "${PRECS[@]}"; do
  for w in "${WORKLOADS[@]}"; do
    a=$(./gawk-rcbase -M -v PREC=$p "${PROG[$w]}"); b=$(./gawk-tessera -M -v PREC=$p "${PROG[$w]}")
    [[ $a == "$b" ]] || { echo "PREC=$p $w: outputs differ: $a vs $b" >&2; exit 1; }
    echo "  PREC=$p $w: $a"
  done
done

echo
echo "== timing: $RUNS runs =="
mkdir -p ../results
RAW="../results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for p in "${PRECS[@]}"; do
  for w in "${WORKLOADS[@]}"; do
    for ((r = 1; r <= RUNS; r++)); do
      tessera_wait_quiet | tee -a "$RAW"
      # Alternate the arms so any drift in machine load hits both alike.
      for arm in "${ARMS[@]}"; do
        t=$( { /usr/bin/time -f %e taskset -c "$CPU" ./gawk-$arm -M -v PREC=$p "${PROG[$w]}" >/dev/null; } 2>&1 )
        echo "$p $w $arm $r $t" | tee -a "$RAW"   # prec workload arm run seconds
      done
    done
  done
done

echo
echo "== median seconds ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
t = collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    p, w, arm, _, s = line.split()
    t[(int(p), w, arm)].append(float(s))
print(f"{'PREC':>5} {'workload':<8} {'rcbase':>8} {'tessera':>8} {'speedup':>8}")
for p, w in sorted({(p, w) for p, w, _ in t}, key=lambda k: (k[0], k[1] != "half")):
    b, x = statistics.median(t[(p, w, "rcbase")]), statistics.median(t[(p, w, "tessera")])
    print(f"{p:>5} {w:<8} {b:>8.3f} {x:>8.3f} {b / x:>7.2f}x")
EOF
