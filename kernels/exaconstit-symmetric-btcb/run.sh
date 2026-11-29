#!/usr/bin/env bash
#
# Times the two arms built by build.sh.
#
#   ./run.sh [rounds] [dof ...]     defaults: 3 rounds, dof = 8 27
#                                   (n = 3 dof: 24 and 81)
#
# For each size, a symmetric C (sym=1: rw calls exa_btcb_sym) and an
# asymmetric one (sym=0: the guard fails, both arms call exa_btcb). Pinned to
# CPU $CPU, arms alternated within each round. Raw lines and the summary go to
# results/<date>.txt.
#
# These are the committed kernels, i.e. the slow sym_v1 form; see the README
# before reading anything into the numbers but the negative result.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

ROUNDS="${1:-$RUNS}"
shift || true
DOFS=("$@")
[[ ${#DOFS[@]} -gt 0 ]] || DOFS=(8 27)
# 0 lets the driver pick a site count giving ~150 MB of K, out of cache.
NSITES="${NSITES:-0}"
for arm in rw base; do [[ -x build/exaconstit_btcb_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

echo "== the kernels agree =="
for d in "${DOFS[@]}"; do EXA_ARM=rw build/exaconstit_btcb_rw 64 "$d" 1 --verify | grep -E 'rel'; done

mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# exaconstit B^T C B, $(date), CPU $CPU, $ROUNDS rounds, $NSITES sites, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
for d in "${DOFS[@]}"; do
  for sym in 1 0; do
    for ((r = 1; r <= ROUNDS; r++)); do
      tessera_wait_quiet | tee -a "$RAW"
      for arm in rw base; do
        EXA_ARM=$arm taskset -c "$CPU" "build/exaconstit_btcb_$arm" "$NSITES" "$d" "$sym" | tee -a "$RAW"
      done
    done
  done
done

echo | tee -a "$RAW"
python3 - "$RAW" <<'EOF' | tee -a "$RAW"
import sys, statistics, collections
t = collections.defaultdict(list)
for line in open(sys.argv[1]):
    if not line.startswith("arm="):
        continue
    f = dict(kv.split("=", 1) for kv in line.split())
    t[(int(f["dof"]), int(f["n"]), int(f["sym"]), f["arm"])].append(float(f["ns_per_op"]))
print("== median ns per call; speedup = base / rw ==")
print(f"{'dof':>4} {'n':>4} {'sym':>3} {'rw':>9} {'base':>9} {'speedup':>8}")
for k in sorted({k[:3] for k in t}, key=lambda k: (k[0], -k[2])):
    rw, base = statistics.median(t[k + ("rw",)]), statistics.median(t[k + ("base",)])
    print(f"{k[0]:>4} {k[1]:>4} {k[2]:>3} {rw:>9.1f} {base:>9.1f} {base / rw:>7.2f}x")
EOF
