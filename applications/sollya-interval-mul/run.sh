#!/usr/bin/env bash
#
# Sollya with the Tessera rules in its interval header (mpfi-compat.h); see
# build.sh for the rules and which files they apply in.
#
#   ./run.sh [runs] [script ...]    default: 5 runs, every workload
#                                            but check032 (~40 s a run)
#
# Arms (built by build.sh):
#   clang    the ordinary build, every file with the system clang
#   rcbase   the rule files through reactant-clang, no rules
#   tessera  the rule files through reactant-clang, rules applied
#
# Workloads are Sollya's own test scripts (tests-tool), every one that runs
# long enough to time (~0.5 s or more); the shorter ones are only checked, by
# check.sh. Each arm's output is checked against the reference first.
#
# 1 thread, pinned to CPU $CPU (default 8). Wall time of the whole sollya run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE/build"

RUNS="${1:-$RUNS}"
shift || true
T="$SOLLYA_DIR/tests-tool"
ARMS=(clang rcbase tessera)
declare -A WHAT=(
  [check001]="evaluate, checkinfnorm"
  [check005]="infnorm, integral"
  [check011]="simplify, taylor"
  [check012]="autodiff, fpminimax"
  [check013]="taylorform, sup/inf"
  [check015]="supnorm"
  [check019]="misc"
  [check020]="remez, horner"
  [check021]="chebyshevform"
  [check030]="annotatefunction, diff"
  [check032]="interpolate, dirtyinfnorm"
)
WORKLOADS=("$@")
[[ ${#WORKLOADS[@]} -gt 0 ]] || WORKLOADS=(check001 check005 check011 check012 check013 check015 check019 check020 check021 check030)

echo "== same output as the reference =="
for w in "${WORKLOADS[@]}"; do
  for arm in "${ARMS[@]}"; do
    # sollya exits 3 on success
    { GNUTERM=unknown ./sollya-$arm < "$T/$w.sollya" 2>&1 || true; } | cmp -s - "$T/$w.sollya.reference" \
      || { echo "$w ($arm): output differs from the reference" >&2; exit 1; }
  done
  echo "  $w: all arms match"
done

echo
echo "== timing: $RUNS runs =="
mkdir -p ../results
RAW="../results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for w in "${WORKLOADS[@]}"; do
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet | tee -a "$RAW"
    # Alternate the arms so any drift in machine load hits all alike.
    for arm in "${ARMS[@]}"; do
      t=$( { GNUTERM=unknown /usr/bin/time -f %e taskset -c "$CPU" ./sollya-$arm < "$T/$w.sollya" >/dev/null || true; } 2>&1 | tail -1 )
      echo "$w $arm $r $t" | tee -a "$RAW"   # workload arm run seconds
    done
  done
done

echo
echo "== median seconds ($RAW) =="
WHAT_LIST=$(for w in "${WORKLOADS[@]}"; do echo "$w=${WHAT[$w]:-}"; done)
python3 - "$RAW" "$WHAT_LIST" <<'EOF'
import sys, statistics, collections
t = collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    w, arm, _, s = line.split()
    t[(w, arm)].append(float(s))
what = dict(l.split("=", 1) for l in sys.argv[2].splitlines() if l)
print(f"{'script':<9} {'exercises':<26} {'clang':>7} {'rcbase':>7} {'tessera':>7} {'vs rcbase':>9} {'vs clang':>9}")
for w in dict.fromkeys(w for w, _ in t):
    c, b, x = (statistics.median(t[(w, a)]) for a in ("clang", "rcbase", "tessera"))
    print(f"{w:<9} {what.get(w, ''):<26} {c:>7.2f} {b:>7.2f} {x:>7.2f} {b / x:>8.2f}x {c / x:>8.2f}x")
EOF
