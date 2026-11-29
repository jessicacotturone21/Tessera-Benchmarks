#!/usr/bin/env bash
#
# Runs the MPFR microbenchmarks built by build.sh, every arm, alternating.
#
#   ./run.sh [rounds] [benchmark ...]
#       defaults: 3 rounds; every *_bench in build/
#
# Each binary prints, per precision, ns_per_op and the final value (which must
# agree across arms). Pinned to CPU $CPU. Raw lines and a median table go to
# results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

ROUNDS="${1:-$RUNS}"
shift || true
BENCHES=("$@")
[[ ${#BENCHES[@]} -gt 0 ]] || BENCHES=($(cd src && ls *_bench.c | sed 's/\.c$//'))
for b in "${BENCHES[@]}"; do [[ -x build/${b}_annotated ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# MPFR microbenchmarks, $(date), CPU $CPU, $ROUNDS rounds, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
for b in "${BENCHES[@]}"; do
  for ((r = 1; r <= ROUNDS; r++)); do
    tessera_wait_quiet | tee -a "$RAW"
    for arm in gxx rcbase annotated; do
      taskset -c "$CPU" "build/${b}_$arm" | sed "s/^/$b $arm $r /" | tee -a "$RAW"
    done
  done
done

echo | tee -a "$RAW"
python3 - "$RAW" <<'EOF' | tee -a "$RAW"
import re, sys, statistics, collections
t, vals = collections.defaultdict(list), collections.defaultdict(set)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    m = re.match(r"(\S+) (\S+) \d+ prec=(\d+) (.*)", line)
    if not m:
        continue
    b, arm, prec, rest = m[1], m[2], int(m[3]), m[4]
    if (n := re.search(r"ns_per_op=([0-9.]+)", rest)):
        t[(b, prec, arm)].append(float(n[1]))
    elif (v := re.search(r"final_value=(\S+)", rest)):
        vals[(b, prec)].add(v[1])
print("== median ns per op; speedup = rcbase / annotated ==")
print(f"{'benchmark':<26} {'prec':>5} {'gxx':>8} {'rcbase':>8} {'annotated':>9} {'speedup':>8}  values")
for b, prec in sorted({k[:2] for k in t}):
    g, r, a = (statistics.median(t[(b, prec, arm)]) for arm in ("gxx", "rcbase", "annotated"))
    same = "agree" if len(vals[(b, prec)]) <= 1 else "DIFFER"
    print(f"{b:<26} {prec:>5} {g:>8.1f} {r:>8.1f} {a:>9.1f} {r / a:>7.2f}x  {same}")
EOF
