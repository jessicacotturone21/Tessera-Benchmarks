#!/usr/bin/env bash
#
# Times the arms built by build.sh on ols() at four sizes; writes
# results/<date>.txt.
#
#   ./run.sh [runs]       default: RUNS from env.sh
#
# 1 BLAS thread, pinned to CPU $CPU. Each run of an arm is one invocation of
# the program, `ols_<arm> ols n m 7`, which times ols() 7 times and prints the
# median of the 7 (the statistic the paper quotes) and the relative residual of
# the solution against naive, BLAS-free normal equations. The arms are
# interleaved within each run; the table gives, per arm, the best and the
# median of the runs' medians.
#
# Timed: rcbase, stated, derived, and the negatives whose maths is unchanged
# (neg_nofact, neg_norestrict, neg_noescape). They keep dgesv but still get the
# fact-free gemm -> syrk rule (L3), so they show how much of the speedup is
# syrk and how much is posv. neg_beta1 and neg_xxt compute something else
# (XᵀX + G with G uninitialised; X Xᵀ), so their output is not an OLS solution;
# build.sh checks them, they are not run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

RUNS="${1:-$RUNS}"
REPS=7
SIZES=("500 250" "1000 500" "2000 1000" "4000 2000")
ARMS=(rcbase stated derived neg_nofact neg_norestrict neg_noescape)
for arm in "${ARMS[@]}"; do [[ -x build/ols_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

mkdir -p results
RES="results/$(date +%F).txt"
{
  tessera_header
  echo "# uptime at start: $(uptime)"
  echo "# each run: ols_<arm> ols n m $REPS (prints the median of $REPS timings of ols()); OPENBLAS_NUM_THREADS=1, taskset -c $CPU"
  echo "# raw: size run arm median_s err"
} > "$RES"
for size in "${SIZES[@]}"; do
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet
    for arm in "${ARMS[@]}"; do
      line=$(taskset -c "$CPU" "build/ols_$arm" ols $size "$REPS")
      t=$(sed 's/.*median_s=\([^ ]*\).*/\1/' <<< "$line")
      e=$(sed 's/.*err=\([^ ]*\).*/\1/' <<< "$line")
      echo "raw ${size/ /x} $r $arm $t $e" | tee -a "$RES"
    done
  done
done
echo "# uptime at end: $(uptime)" >> "$RES"

python3 - "$RES" <<'EOF' | tee -a "$RES"
import sys, statistics, collections
t, err = collections.defaultdict(list), collections.defaultdict(set)
for line in open(sys.argv[1]):
    if line.startswith("raw "):
        _, size, _, arm, s, e = line.split()
        t[(size, arm)].append(float(s)); err[(size, arm)].add(e)
sizes = list(dict.fromkeys(k[0] for k in t))
arms = list(dict.fromkeys(k[1] for k in t))
for stat, f in (("best", min), ("median", statistics.median)):
    print(f"\n== {stat} of {len(t[(sizes[0], 'rcbase')])} runs (each the median of 7 timings of ols()), seconds; speedup = rcbase / arm")
    print(f"{'size':>10} " + " ".join(f"{a:>14}" for a in arms) + "   stated x  derived x  neg_nofact x")
    for s in sizes:
        v = {a: f(t[(s, a)]) for a in arms}
        b = v["rcbase"]
        print(f"{s:>10} " + " ".join(f"{v[a]:>14.6f}" for a in arms) +
              f"   {b / v['stated']:>7.2f}x  {b / v['derived']:>8.2f}x  {b / v['neg_nofact']:>11.2f}x")
print("\n== relative residual of the solution (the same in every run of an arm)")
print(f"{'size':>10} " + " ".join(f"{a:>14}" for a in arms))
for s in sizes:
    print(f"{s:>10} " + " ".join(f"{','.join(sorted(err[(s, a)])):>14}" for a in arms))
EOF
echo "results: $RES"
