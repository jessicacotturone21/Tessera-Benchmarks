#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [-m M -d D]      defaults: 5 runs, -m 151 -d 24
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
ARMS=(rcbase tessera)
for arm in "${ARMS[@]}"; do [[ -x build/interop_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

echo "== timing: $RUNS runs (${ARGS[*]:-defaults}) =="
mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for ((r = 1; r <= RUNS; r++)); do
  tessera_wait_quiet | tee -a "$RAW"
  # Alternate the arms so any drift in machine load hits both alike.
  for arm in "${ARMS[@]}"; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" "build/interop_$arm" ${ARGS[@]+"${ARGS[@]}"} 2>/dev/null |
      sed "s/^/$arm $r /" | tee -a "$RAW"
  done
done

echo
echo "== summary ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
times, info = collections.defaultdict(list), collections.defaultdict(dict)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    arm, _, kind, *rest = line.split()
    if kind == "time":
        for name, val in zip(rest[::2], rest[1::2]):
            times[(arm, name)].append(float(val))
    else:
        info[arm][(kind, rest[0])] = " ".join(rest)
for arm in ("rcbase", "tessera"):
    for i, text in enumerate(info[arm].values()):
        print(f"{arm if i == 0 else '':8} {text}")
print(f"\n{'median seconds':16} {'rcbase':>9} {'tessera':>9} {'speedup':>8}")
total = {"rcbase": 0.0, "tessera": 0.0}
for name in ("pde", "gram", "dense_solve", "mpfr"):
    b, t = (statistics.median(times[(a, name)]) for a in ("rcbase", "tessera"))
    total["rcbase"] += b; total["tessera"] += t
    print(f"{name:16} {b:9.5f} {t:9.5f} {b / t:7.2f}x")
print(f"{'total':16} {total['rcbase']:9.5f} {total['tessera']:9.5f} {total['rcbase'] / total['tessera']:7.2f}x")
EOF
