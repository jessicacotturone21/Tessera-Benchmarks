#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [elements ...]    defaults: 3 runs, 96 128
#
# 1 MPI rank, 1 thread, pinned to CPU $CPU, -iga_degree 1. Times from
# -log_view: KSPSolve (which includes PCSetUp here) and the whole run. Raw runs
# and the summary go to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

RUNS="${1:-$RUNS}"
shift || true
SIZES=("$@")
[[ ${#SIZES[@]} -gt 0 ]] || SIZES=(96 128)
ARMS=(rcbase tessera)
for arm in "${ARMS[@]}"; do [[ -x build/poisson3d_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# PetIGA Poisson3D, $(date), CPU $CPU, $RUNS runs, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
echo "# elements arm run kspsolve_seconds total_seconds iterations" | tee -a "$RAW"
run() {
  OMP_NUM_THREADS=1 taskset -c "$CPU" "build/poisson3d_$1" -iga_elements "$2" -iga_degree 1 \
      -log_view -ksp_converged_reason 2>/dev/null |
    awk '/^KSPSolve /{k=$4} /^Time \(sec\):/{t=$3} /iterations/{i=$NF} END{printf "%.4f %.4f %s\n", k, t, i}'
}
# Alternate the arms so any drift in machine load hits both alike.
for n in "${SIZES[@]}"; do
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet | tee -a "$RAW"
    for arm in "${ARMS[@]}"; do
      echo "$n $arm $r $(run "$arm" "$n")" | tee -a "$RAW"
    done
  done
done

echo | tee -a "$RAW"
python3 - "$RAW" <<'EOF' | tee -a "$RAW"
import sys, statistics, collections
ksp, tot, its = collections.defaultdict(list), collections.defaultdict(list), {}
for line in open(sys.argv[1]):
    f = line.split()
    if line.startswith("#") or len(f) < 6:
        continue
    n, arm = int(f[0]), f[1]
    ksp[(n, arm)].append(float(f[3])); tot[(n, arm)].append(float(f[4])); its[(n, arm)] = f[5]
med = statistics.median
print("== median seconds ==")
print(f"{'n':>5} {'rcbase ksp':>11} {'tessera ksp':>12} {'speedup':>8} {'rcbase total':>13} {'tessera total':>14} {'speedup':>8}  iterations")
for n in sorted({n for n, _ in ksp}):
    kb, kt, tb, tt = med(ksp[(n, "rcbase")]), med(ksp[(n, "tessera")]), med(tot[(n, "rcbase")]), med(tot[(n, "tessera")])
    print(f"{n:>5} {kb:>11.3f} {kt:>12.3f} {kb / kt:>7.2f}x {tb:>13.3f} {tt:>14.3f} {tb / tt:>7.2f}x  "
          f"{its[(n, 'rcbase')]} -> {its[(n, 'tessera')]}")
EOF
