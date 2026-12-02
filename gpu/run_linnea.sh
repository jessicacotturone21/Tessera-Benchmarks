#!/usr/bin/env bash
#
# Times build_linnea.sh's arms on Linnea's five programs at
# kernels/openblas-linnea's sizes, with the protocol in env.sh:
#
#   base        OpenBLAS on the CPU, as written
#   gpu         tessera_gpu.h's rules: every call as written, on the GPU
#   linnea_gpu  Linnea's rules, then tessera_gpu.h's: the specialized routine
#               the facts allow, on the GPU
#   linnea_cpu  bench_linnea_gpu with no GPU visible (CUDA_VISIBLE_DEVICES=):
#               Linnea's rewrites on OpenBLAS alone
#
# THREADS (default 16) is OpenBLAS's thread count, 1 or a multiple of 8 up to
# 64 (the wheel's MAX_THREADS; more would silently be 64): 1 is pinned to CPU,
# 8k to one thread per core on k chiplets, CPU's first, then the next ones up,
# wrapping round and skipping CPU 0's chiplet (env.sh). Each run waits until
# every chiplet it uses is idle. THREADS=best gives each arm, per case, the
# thread count in linnea_best_threads.txt (the fastest in the sweeps it names;
# 16 for an arm or case it does not list), in one pass. RUNS runs per arm, arms interleaved; each run is one process that
# times its program REPS times (default 7) and reports the median, so the first
# rep's CUDA start-up is left out. Every GPU arm's time includes its copies to
# and from the device. Reported: median [min, max] of the RUNS per-run medians,
# and each arm's speedup over base. The first run of each arm also computes the
# relative residual or error of every result against naive BLAS-free loops.
# Writes results_linnea/<date>_<time>.txt (all raw times) and .csv.
#
#   ./run_linnea.sh [runs]
#   CASES_ONLY="ols 2000 1000" ./run_linnea.sh 1      one case, for testing
#   THREADS="1 16 32 48 64" ARMS="base linnea_cpu" CHECK=0 \
#     CASES_ONLY="ols 4000 2000;tri 4000 2000" ./run_linnea.sh 3
#                                 a CPU thread sweep: some arms, cases separated
#                                 by ';', no reference checks
#
#   THREADS=best ./run_linnea.sh                      each CPU arm at its best
#
# The GPU is CUDA's default; to use another, set CUDA_VISIBLE_DEVICES (if GPU 0
# is broken, CUDA_VISIBLE_DEVICES=1).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"
cd "$HERE"
RUNS="${1:-$RUNS}"
REPS="${REPS:-7}"
read -ra ARMS <<< "${ARMS:-base gpu linnea_gpu linnea_cpu}"
CASES=(
  "ols 500 250" "ols 1000 500" "ols 2000 1000" "ols 4000 2000"
  "gls 500 125" "gls 1000 250" "gls 2000 500" "gls 3000 750"
  "opt 500 250" "opt 1000 500" "opt 2000 1000" "opt 4000 2000"
  "tri 500 250" "tri 1000 500" "tri 2000 1000" "tri 4000 2000"
  "diag 500 250" "diag 1000 500" "diag 2000 1000" "diag 4000 2000"
)
[[ -n ${CASES_ONLY:-} ]] && IFS=';' read -ra CASES <<< "$CASES_ONLY"
for b in base gpu linnea_gpu; do
  [[ -x build_linnea/bench_$b ]] || { echo "run ./build_linnea.sh first" >&2; exit 1; }
done
# Runs arm $1 with $2 OpenBLAS threads, pinned to CPUs $3, with the rest of the
# arguments; linnea_cpu is bench_linnea_gpu with every GPU hidden, the other
# arms see what the caller's environment lets them.
run_arm() {
  local arm=$1 threads=$2 cpus=$3; shift 3
  if [[ $arm == linnea_cpu ]]; then
    CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=$threads OMP_NUM_THREADS=$threads \
      taskset -c "$cpus" build_linnea/bench_linnea_gpu "$@"
  else
    OPENBLAS_NUM_THREADS=$threads OMP_NUM_THREADS=$threads \
      taskset -c "$cpus" "build_linnea/bench_$arm" "$@"
  fi
}
# The thread count of arm $2 on case $1 in a THREADS=best run.
best_threads() {
  awk -v c="$1" -v a="$2" '!/^#/ && NF == 5 && $1 " " $2 " " $3 == c && $4 == a {print $5; f=1}
    END {if (!f) print 16}' "$BEST_FILE"
}

mkdir -p results_linnea
out=results_linnea/$(date +%F_%H%M%S)
chiplet_of() { cat /sys/devices/system/cpu/cpu$1/cache/index3/shared_cpu_list; }
# For 8k threads: the CPUs (one per core) and the chiplets to wait for, from
# k chiplets starting at CPU's and skipping CPU 0's. A chiplet is 8 cores here.
cores=$(grep -c '^processor' /proc/cpuinfo); cores=$((cores / 2))
place() {
  local k=$1 c=$((CPU / 8 * 8)) cpus=() chips=()
  while ((${#cpus[@]} < k)); do
    ((c != 0)) && { cpus+=("$c-$((c + 7))"); chips+=("$(chiplet_of $c)"); }
    c=$(((c + 8) % cores))
  done
  (IFS=,; echo "${cpus[*]} ${chips[*]}")
}
echo "kernel,n,m,threads,variant,median_s,min_s,max_s,err" > "$out.csv"
{
tessera_header
echo "# OpenBLAS: $(sed -n "s/.*OPENBLAS_VERSION \" *\(.*[^ ]\) *\".*/\1/p" "$SCIPY_OPENBLAS_DIR/include/openblas_config.h") (scipy-openblas32 wheel, $SCIPY_OPENBLAS_DIR)"
echo "# GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}; $(nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader 2>/dev/null | paste -sd ';' -)"
echo "# CUDA: $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([^,]*\).*/\1/p'))"
echo "# $REPS timed reps per process (median of them is the run's time); RUNS = $RUNS processes per arm"
# The CPUs a run with $1 threads is pinned to, and the chiplets it waits for.
placement() {
  case $1 in
    1) echo "$CPU $(chiplet_of $CPU)" ;;
    8 | 16 | 24 | 32 | 40 | 48 | 56 | 64) place $(($1 / 8)) ;;
    *) echo "THREADS: 1, a multiple of 8 up to 64, or best (got $1)" >&2; exit 1 ;;
  esac
}
BEST_FILE="${BEST_FILE:-linnea_best_threads.txt}"
[[ ${THREADS:-16} != best ]] || [[ -f $BEST_FILE ]] || { echo "no $BEST_FILE" >&2; exit 1; }
[[ ${THREADS:-16} == best ]] && echo "# THREADS=best: per arm and case from $BEST_FILE"
for pass in ${THREADS:-16}; do
  [[ $pass == best ]] && echo "## each arm at its best thread count" ||
    echo "## $pass thread(s), pinned to CPUs $(placement $pass | cut -d' ' -f1)"
  for c in "${CASES[@]}"; do
    # Each arm's thread count and CPUs; every run waits for the chiplets of
    # the arm that uses the most (the placements nest).
    declare -A TH=() CP=() T=() ERR=()
    most=1
    for arm in "${ARMS[@]}"; do
      TH[$arm]=$pass; [[ $pass == best ]] && TH[$arm]=$(best_threads "$c" $arm)
      read -r CP[$arm] _ <<< "$(placement ${TH[$arm]})"
      ((TH[$arm] > most)) && most=${TH[$arm]}
    done
    read -r _ CHIPLET <<< "$(placement $most)"
    for ((r = 1; r <= RUNS; r++)); do
      tessera_wait_quiet
      for arm in "${ARMS[@]}"; do
        nocheck=nocheck; ((r == 1 && ${CHECK:-1})) && nocheck=
        threads=${TH[$arm]}
        line=$(run_arm $arm $threads "${CP[$arm]}" $c "$REPS" $nocheck)
        echo "raw threads=$threads run $r $arm $line"
        T[$arm]+="$(sed 's/.*median_s=\([^ ]*\).*/\1/' <<< "$line") "
        ((r == 1)) && ERR[$arm]=$(sed 's/.*err=\([^ ]*\).*/\1/' <<< "$line")
      done
    done
    for arm in "${ARMS[@]}"; do
      threads=${TH[$arm]}
      med=$(tessera_median <<< "${T[$arm]}")
      printf 'threads=%-2s %-16s %-11s %-30s err %s\n' "$threads" "$c" "$arm" "$med s" "${ERR[$arm]}"
      read -r k n m <<< "$c"; read -r md mn mx <<< "$(tr -d '[],' <<< "$med")"
      echo "$k,$n,$m,$threads,$arm,$md,$mn,$mx,${ERR[$arm]}" >> "$out.csv"
    done
    for arm in "${ARMS[@]}"; do
      [[ $arm != base && -n ${T[base]:-} ]] || continue
      python3 -I -c 'import sys, statistics as s; a, b = (s.median(map(float, x.split())) for x in sys.argv[1:3]); print("threads=%-2s %-16s %-11s speedup %.2fx" % (sys.argv[3], sys.argv[4], sys.argv[5], a / b))' \
        "${T[base]}" "${T[$arm]}" "${TH[$arm]}" "$c" "$arm"
    done
  done
done
} 2>&1 | tee "$out.txt"
