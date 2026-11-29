#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [d K S M]      defaults: 5 runs, 10 4000 20000 16384
#
# 1 thread, pinned to CPU $CPU; times are the program's own, medians over the
# runs. Raw runs and the summary go to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

RUNS="${1:-$RUNS}"
shift || true
ARGS=("$@")
ARMS=(macro rcbase tessera)
for arm in "${ARMS[@]}"; do [[ -x build/certify_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

echo "== timing: $RUNS runs (${ARGS[*]:-defaults}) =="
mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for ((r = 1; r <= RUNS; r++)); do
  tessera_wait_quiet | tee -a "$RAW"
  # Alternate the arms so any drift in machine load hits all alike.
  for arm in "${ARMS[@]}"; do
    OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" "build/certify_$arm" ${ARGS[@]+"${ARGS[@]}"} |
      sed "s/^/$arm $r /" | tee -a "$RAW"
  done
done

echo
echo "== summary ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
arms = ("macro", "rcbase", "tessera")
times, info = collections.defaultdict(list), collections.defaultdict(dict)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    arm, _, kind, *rest = line.split()
    if kind == "time":
        for name, val in zip(rest[::2], rest[1::2]):
            times[(arm, name)].append(float(val))
    else:
        info[rest[0]][arm] = rest[1]
for name, vals in info.items():
    print(f"{name:16} " + "  ".join(f"{a} {vals[a]}" for a in arms))
print(f"\n{'median seconds':16} {'macro':>9} {'rcbase':>9} {'tessera':>9} {'vs rcbase':>10} {'vs macro':>9}")
for name in ("fit", "mpfr", "mpfi"):
    mc, b, t = (statistics.median(times[(a, name)]) for a in arms)
    print(f"{name:16} {mc:9.5f} {b:9.5f} {t:9.5f} {b / t:9.2f}x {mc / t:8.2f}x")
EOF
