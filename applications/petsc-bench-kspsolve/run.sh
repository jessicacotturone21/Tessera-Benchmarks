#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [n ...]        defaults: 5 runs, n = 22 34 45 64 100 128 160
#
# Five arms: the four builds (stripped, manual = as shipped, tessera = stripped
# plus the fact, shipped_tessera = as shipped plus the fact), plus manual run
# with -ksp_type cg, the solver choice a user can make without changing the
# code (CG + ICC).
#
# n = 22, 34, 45 give about 10k, 40k and 90k unknowns, the sizes of
# ../petsc-ksp-tutorials; 64-160 are the benchmark's larger sizes.
#
# Each run is 1 MPI rank, 1 thread, pinned to CPU $CPU, with the benchmark's
# default options plus -log_view. Three times per run:
#   - the benchmark's own "KSPSolve:" line (PCSetUp + KSPSolve);
#   - the whole program: -log_view's "Time (sec)", PetscInitialize to
#     PetscFinalize (assembly, the solve, the error check);
#   - the wall time of the process. It adds about 0.7 s of OpenMPI's MPI_Init
#     (hwloc reads ~22,000 /sys files on this 192-thread machine), the same in
#     every arm and not the program's work, so it is recorded but not summarized.
# Raw runs and the summary go to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

RUNS="${1:-$RUNS}"
shift || true
SIZES=("$@")
[[ ${#SIZES[@]} -gt 0 ]] || SIZES=(22 34 45 64 100 128 160)
ARMS=(stripped manual manual+cg tessera shipped_tessera)
# An arm is a binary and the options it runs with.
bin() { echo "build/bench_${1%%+*}"; }
opts() { [[ $1 == *+cg ]] && echo "-ksp_type cg" || true; }
for arm in stripped manual tessera shipped_tessera; do [[ -x build/bench_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# bench_kspsolve, $(date), CPU $CPU, $RUNS runs, n = ${SIZES[*]}, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
echo "# n arm run seconds iterations error_norm program_seconds process_wall_seconds" | tee -a "$RAW"
run() {
  local t0=$EPOCHREALTIME out t1
  out=$(OMP_NUM_THREADS=1 taskset -c "$CPU" "$(bin "$1")" -n "$2" $(opts "$1") -log_view 2>/dev/null)
  t1=$EPOCHREALTIME
  awk -v w="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.6f", b - a}')" \
    '/^KSPSolve:/{t=$2} /^KSP iters:/{i=$3} /^Error norm:/{e=$3} /^Time \(sec\):/{p=$3} END{print t, i, e, p, w}' <<<"$out"
}
# Alternate the binaries so any drift in machine load hits all of them alike.
for n in "${SIZES[@]}"; do
  for ((r = 1; r <= RUNS; r++)); do
    tessera_wait_quiet | tee -a "$RAW"
    for arm in "${ARMS[@]}"; do
      echo "$n $arm $r $(run "$arm" "$n")" | tee -a "$RAW"
    done
  done
done

# summarize COLUMN TITLE EXTRA: medians and speedups of one time column;
# EXTRA=1 also prints the iterations and error norms.
summarize() {
awk -v arms="${ARMS[*]}" -v col="$1" -v title="$2" -v extra="$3" '
  /^#/ || NF < 4 { next }
  BEGIN { na = split(arms, a, " ") }
  { k = $1 " " $2; v[k, ++c[k]] = $col; it[k] = $5; err[k] = $6
    if (!(k in lo) || $col < lo[k]) lo[k] = $col; if (!(k in hi) || $col > hi[k]) hi[k] = $col
    if (!($1 in seen)) { seen[$1] = 1; ns[++nn] = $1 } }
  # Median, not mean: a solve of a few ms can double when the machine is busy
  # for a moment, and one such run would pull a mean off.
  function median(k,   n, i, j, t, x) {
    n = c[k]
    for (i = 1; i <= n; i++) x[i] = v[k, i]
    for (i = 2; i <= n; i++) { t = x[i]; for (j = i - 1; j >= 1 && x[j] > t; j--) x[j + 1] = x[j]; x[j + 1] = t }
    return n % 2 ? x[(n + 1) / 2] : (x[n / 2] + x[n / 2 + 1]) / 2
  }
  function speedups(base, title,   i, j, b) {
    printf "\nspeedup over %s\n%-5s", title, "n"
    for (i = 1; i <= na; i++) if (a[i] != base) printf " %-10s", a[i]
    printf "\n"
    for (j = 1; j <= nn; j++) {
      b = median(ns[j] " " base); printf "%-5s", ns[j]
      for (i = 1; i <= na; i++) if (a[i] != base) printf " %-10s", sprintf("%.2fx", b / median(ns[j] " " a[i]))
      printf "\n"
    }
  }
  END {
    printf "\n== median %s seconds [min, max] ==\n%-5s", title, "n"
    for (i = 1; i <= na; i++) printf " %-26s", a[i]
    printf "\n"
    for (j = 1; j <= nn; j++) {
      printf "%-5s", ns[j]
      for (i = 1; i <= na; i++) printf " %-26s", sprintf("%.4f [%.4f, %.4f]", median(ns[j] " " a[i]), lo[ns[j] " " a[i]], hi[ns[j] " " a[i]])
      printf "\n"
    }
    speedups("stripped", "stripped (nothing declared: gmres ilu)")
    speedups("manual", "manual (as shipped: gmres icc)")
    if (!extra) exit

    printf "\nKSP iterations\n%-5s", "n"
    for (i = 1; i <= na; i++) printf " %-10s", a[i]
    printf "\n"
    for (j = 1; j <= nn; j++) { printf "%-5s", ns[j]; for (i = 1; i <= na; i++) printf " %-10s", it[ns[j] " " a[i]]; printf "\n" }

    # CG and GMRES stop on different residuals, so accuracy is not held equal.
    printf "\nfinal error norm (accuracy is not held equal across solvers)\n%-5s", "n"
    for (i = 1; i <= na; i++) printf " %-10s", a[i]
    printf "\n"
    for (j = 1; j <= nn; j++) { printf "%-5s", ns[j]; for (i = 1; i <= na; i++) printf " %-10s", err[ns[j] " " a[i]]; printf "\n" }
  }' "$RAW"
}
{ summarize 4 KSPSolve 1; summarize 7 "whole-program (PetscInitialize to PetscFinalize)" 0; } > "$RAW.summary"
cat "$RAW.summary" >> "$RAW"; cat "$RAW.summary"; rm -f "$RAW.summary"
