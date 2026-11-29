#!/usr/bin/env bash
#
# Times the two arms built by build.sh, as in the README's table.
#
#   ./run.sh [rounds] [n ...]     defaults: 3 rounds, n = 6 10 14
#                                 (n x n x n hex8 elements)
#
# For each size, both a symmetric tangent (sym=1: the guard holds, rw runs CG)
# and an asymmetric one (sym=0: the guard fails, both arms run GMRES -- the
# guard-overhead control, where the checksums must be identical). Each run
# does 3 solves (the driver's reps); tol 1e-8, Jacobi-preconditioned. Pinned
# to CPU $CPU, arms alternated within each round. Raw lines and the summary go
# to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

ROUNDS="${1:-$RUNS}"
shift || true
SIZES=("$@")
[[ ${#SIZES[@]} -gt 0 ]] || SIZES=(6 10 14)
for arm in rw base; do [[ -x build/exaconstit_solve_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

echo "== premise: the operator is symmetric exactly when the tangent is =="
for sym in 1 0; do EXA_ARM=rw build/exaconstit_solve_rw 6 "$sym" --verify | grep -E 'asymmetry|applies'; done

mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# exaconstit solver dispatch, $(date), CPU $CPU, $ROUNDS rounds, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
for n in "${SIZES[@]}"; do
  for sym in 1 0; do
    for ((r = 1; r <= ROUNDS; r++)); do
      tessera_wait_quiet | tee -a "$RAW"
      for arm in rw base; do
        EXA_ARM=$arm taskset -c "$CPU" "build/exaconstit_solve_$arm" "$n" "$sym" 3 | tee -a "$RAW"
      done
    done
  done
done

echo | tee -a "$RAW"
python3 - "$RAW" <<'EOF' | tee -a "$RAW"
import re, sys, statistics, collections
t, applies, chk = collections.defaultdict(list), {}, collections.defaultdict(set)
for line in open(sys.argv[1]):
    if not line.startswith("arm="):
        continue
    f = dict(kv.split("=", 1) for kv in line.split())
    k = (f["elems"], int(f["ndof"]), int(f["sym"]))
    t[k + (f["arm"],)].append(float(f["ms_per_solve"]))
    applies[k + (f["arm"],)] = f["applies"]
    chk[k + (f["arm"],)].add(f["checksum"])
print("== median ms per solve; speedup = base / rw ==")
print(f"{'elements':>10} {'ndof':>6} {'sym':>3} {'rw':>9} {'base':>9} {'speedup':>8}  applies (rw/base)  checksums")
for k in sorted({k[:3] for k in t}, key=lambda k: (k[1], -k[2])):
    rw, base = statistics.median(t[k + ("rw",)]), statistics.median(t[k + ("base",)])
    same = "identical" if chk[k + ("rw",)] == chk[k + ("base",)] else "differ"
    print(f"{k[0]:>10} {k[1]:>6} {k[2]:>3} {rw:>9.1f} {base:>9.1f} {base / rw:>7.2f}x  "
          f"{applies[k + ('rw',)]}/{applies[k + ('base',)]}  {same}")
EOF
