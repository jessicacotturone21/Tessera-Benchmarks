#!/usr/bin/env bash
#
# Times the four arms built by build.sh on the five programs at four sizes each,
# with THREADS OpenBLAS threads (default "1 16"): 1 thread pinned to CPU, 8 to
# CPUS8 (CPU's chiplet), 16 to CPU..CPU+15 (two chiplets; each run then waits
# for both to be idle). RUNS runs per arm, arms interleaved; each run is one
# process that times its program 7 times (REPS) and reports the median of the
# 7, with the input copies the solvers overwrite. Reported: median [min, max]
# of the RUNS per-run medians. The first run of each arm also computes the
# relative residual or error of every result against naive BLAS-free loops.
# Then posv_vs_gesv times dgesv and dposv alone on GLS's two systems.
# Writes results/<date>_<time>.txt (all raw times) and the same name .csv.
#   ./run.sh [runs]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
RUNS="${1:-$RUNS}"
REPS="${REPS:-7}"
ARMS=(base norules nofacts tessera)
CASES=(
  "ols 500 250" "ols 1000 500" "ols 2000 1000" "ols 4000 2000"
  "gls 500 125" "gls 1000 250" "gls 2000 500" "gls 3000 750"
  "opt 500 250" "opt 1000 500" "opt 2000 1000" "opt 4000 2000"
  "tri 500 250" "tri 1000 500" "tri 2000 1000" "tri 4000 2000"
  "diag 500 250" "diag 1000 500" "diag 2000 1000" "diag 4000 2000"
)
[[ -n ${CASES_ONLY:-} ]] && CASES=("$CASES_ONLY")   # one case, for testing: CASES_ONLY="ols 500 250"
for arm in "${ARMS[@]}"; do [[ -x build/bench_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done
mkdir -p results
out=results/$(date +%F_%H%M%S)
chiplet_of() { cat /sys/devices/system/cpu/cpu$1/cache/index3/shared_cpu_list; }
echo "kernel,n,m,threads,variant,median_s,min_s,max_s,err" > "$out.csv"
{
tessera_header
echo "# OpenBLAS: $(sed -n "s/.*OPENBLAS_VERSION \" *\(.*[^ ]\) *\".*/\1/p" "$SCIPY_OPENBLAS_DIR/include/openblas_config.h") (scipy-openblas32 wheel, $SCIPY_OPENBLAS_DIR), core $(OPENBLAS_VERBOSE=2 build/posv_vs_gesv 2 1 2>&1 | sed -n "s/^Core: *//p")"
echo "# $REPS timed reps per process (median of them is the run's time); RUNS = $RUNS processes per arm"
for threads in ${THREADS:-1 16}; do
  case $threads in
    1) cpus=$CPU; CHIPLET=$(chiplet_of $CPU) ;;
    8) cpus=$CPUS8; CHIPLET=$(chiplet_of $CPU) ;;
    16) cpus=$CPU-$((CPU + 15)); CHIPLET=$(chiplet_of $CPU),$(chiplet_of $((CPU + 8))) ;;
    *) echo "THREADS: 1, 8 or 16" >&2; exit 1 ;;
  esac
  export OPENBLAS_NUM_THREADS=$threads OMP_NUM_THREADS=$threads
  echo "## $threads thread(s), pinned to CPUs $cpus; waits for $CHIPLET"
  for c in "${CASES[@]}"; do
    declare -A T=() ERR=()
    for ((r = 1; r <= RUNS; r++)); do
      tessera_wait_quiet
      for arm in "${ARMS[@]}"; do
        nocheck=nocheck; ((r == 1)) && nocheck=
        line=$(taskset -c "$cpus" build/bench_$arm $c "$REPS" $nocheck)
        echo "raw threads=$threads run $r $arm $line"
        T[$arm]+="$(sed 's/.*median_s=\([^ ]*\).*/\1/' <<< "$line") "
        ((r == 1)) && ERR[$arm]=$(sed 's/.*err=\([^ ]*\).*/\1/' <<< "$line")
      done
    done
    for arm in "${ARMS[@]}"; do
      med=$(tessera_median <<< "${T[$arm]}")
      printf 'threads=%-2s %-16s %-8s %-30s err %s\n' "$threads" "$c" "$arm" "$med s" "${ERR[$arm]}"
      read -r k n m <<< "$c"; read -r md mn mx <<< "$(tr -d '[],' <<< "$med")"
      echo "$k,$n,$m,$threads,$arm,$md,$mn,$mx,${ERR[$arm]}" >> "$out.csv"
    done
    for arm in norules nofacts tessera; do
      python3 -I -c 'import sys, statistics as s; a, b = (s.median(map(float, x.split())) for x in sys.argv[1:3]); print("threads=%-2s %-16s %-8s speedup %.2fx" % (sys.argv[3], sys.argv[4], sys.argv[5], a / b))' \
        "${T[base]}" "${T[$arm]}" "$threads" "$c" "$arm"
    done
  done
  echo "## dgesv vs dposv alone, $threads thread(s): GLS's systems (n, nrhs) = (500, 126), (125, 1); min of 21"
  for s in "500 126" "125 1" "1000 251" "250 1"; do
    tessera_wait_quiet
    taskset -c "$cpus" build/posv_vs_gesv $s
  done
done
} 2>&1 | tee "$out.txt"
