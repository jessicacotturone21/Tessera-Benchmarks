#!/usr/bin/env bash
#
# Times the arms built by build.sh.
#
#   ./run.sh [runs] [example ...]    defaults: 5 runs, ex2 ex54 ex55 ex56
#
# Five arms: the four builds (stripped, manual = as shipped, tessera = stripped
# plus the fact, shipped_tessera = as shipped plus the fact), plus manual run
# with -ksp_type cg, the solver choice a user can make without changing the
# code (CG + ICC).
#
# Sizes are chosen so every tutorial solves about 10k, 40k and 90k unknowns.
# Each run is 1 MPI rank, 1 thread, pinned to CPU $CPU, with the tutorial's
# default options. The time is from -log_view: KSPSetUp plus KSPSolve where the
# tutorial sets up the solver itself (ex54/55/56), KSPSolve alone where
# KSPSolve does it (ex2), so it counts the preconditioner's factorization
# either way. The whole program is -log_view's "Time (sec)", PetscInitialize
# to PetscFinalize (mesh, assembly, the solve, the tutorial's checks). The wall
# time of the process is recorded too; it adds about 0.7 s of OpenMPI's
# MPI_Init (hwloc reads ~22,000 /sys files on this 192-thread machine), the
# same in every arm and not the program's work, so it is not summarized.
# Raw runs and the summary go to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

RUNS="${1:-$RUNS}"
shift || true
EXAMPLES=("$@")
[[ ${#EXAMPLES[@]} -gt 0 ]] || EXAMPLES=(ex2 ex54 ex55 ex56)
ARMS=(stripped manual manual+cg tessera shipped_tessera)
# Grid points per side for ex2 (N^2 unknowns), elements per side for the
# rest -- ex54 (N+1)^2, ex55 2(N+1)^2, ex56 3(N+1)^3.
declare -A SIZES=([ex2]="100 200 300" [ex54]="99 199 299" [ex55]="70 141 211" [ex56]="14 23 30")
sizeargs() { [[ $1 == ex2 ]] && echo "-m $2 -n $2" || echo "-ne $2"; }
# Whether the tutorial calls KSPSetUp itself, outside KSPSolve.
declare -A SETUP=([ex2]=0 [ex54]=1 [ex55]=1 [ex56]=1)
bin() { echo "build/${1}_${2%%+*}"; }
opts() { [[ $1 == *+cg ]] && echo "-ksp_type cg" || true; }
for ex in "${EXAMPLES[@]}"; do [[ -x build/${ex}_tessera && -x build/${ex}_shipped_tessera ]] || { echo "run ./build.sh first" >&2; exit 1; }; done

mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# KSP tutorials, $(date), CPU $CPU, $RUNS runs, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
echo "# example n arm run seconds iterations program_seconds process_wall_seconds" | tee -a "$RAW"
run() {
  local t0=$EPOCHREALTIME out t1
  out=$(OMP_NUM_THREADS=1 taskset -c "$CPU" "$(bin "$1" "$2")" $(sizeargs "$1" "$3") $(opts "$2") \
      -log_view -ksp_converged_reason 2>/dev/null)
  t1=$EPOCHREALTIME
  awk -v setup="${SETUP[$1]}" -v w="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.6f", b - a}')" \
    '/^KSPSetUp /{s=$4} /^KSPSolve /{t=$4} /iterations/{i=$NF} /^Time \(sec\):/{p=$3}
     END{printf "%.6f %s %s %s\n", t + (setup ? s : 0), i, p, w}' <<<"$out"
}
# Alternate the binaries so any drift in machine load hits all of them alike.
for ex in "${EXAMPLES[@]}"; do
  for n in ${SIZES[$ex]}; do
    for ((r = 1; r <= RUNS; r++)); do
      tessera_wait_quiet | tee -a "$RAW"
      for arm in "${ARMS[@]}"; do
        echo "$ex $n $arm $r $(run "$ex" "$arm" "$n")" | tee -a "$RAW"
      done
    done
  done
done

# summarize COLUMN TITLE: medians and speedups of one time column.
summarize() {
awk -v arms="${ARMS[*]}" -v col="$1" -v title="$2" '
  /^#/ || NF < 5 { next }
  BEGIN { na = split(arms, a, " ") }
  { k = $1 " " $2 " " $3; v[k, ++c[k]] = $col; it[k] = $6
    if (!(k in lo) || $col < lo[k]) lo[k] = $col; if (!(k in hi) || $col > hi[k]) hi[k] = $col
    p = $1 " " $2; if (!(p in seen)) { seen[p] = 1; ps[++np] = p } }
  # Median, not mean: a solve of a few ms can double when the machine is busy
  # for a moment, and one such run would pull a mean off.
  function median(k,   n, i, j, t, x) {
    n = c[k]
    for (i = 1; i <= n; i++) x[i] = v[k, i]
    for (i = 2; i <= n; i++) { t = x[i]; for (j = i - 1; j >= 1 && x[j] > t; j--) x[j + 1] = x[j]; x[j + 1] = t }
    return n % 2 ? x[(n + 1) / 2] : (x[n / 2] + x[n / 2 + 1]) / 2
  }
  function label(p) { return sprintf("%-5s %-4s", substr(p, 1, index(p, " ") - 1), substr(p, index(p, " ") + 1)) }
  END {
    printf "\n== median %s seconds [min, max] ==\n%-5s %-4s", title, "", "n"
    for (i = 1; i <= na; i++) printf " %-26s", a[i]
    printf "\n"
    for (j = 1; j <= np; j++) {
      printf "%s", label(ps[j])
      for (i = 1; i <= na; i++) printf " %-26s", sprintf("%.4f [%.4f, %.4f]", median(ps[j] " " a[i]), lo[ps[j] " " a[i]], hi[ps[j] " " a[i]])
      printf "\n"
    }

    printf "\nspeedup over stripped, and KSP iterations\n%-5s %-4s", "", "n"
    for (i = 2; i <= na; i++) printf " %-10s", a[i]
    printf "   iterations (%s", a[1]; for (i = 2; i <= na; i++) printf " / %s", a[i]; printf ")\n"
    for (j = 1; j <= np; j++) {
      b = median(ps[j] " " a[1]); printf "%s", label(ps[j])
      for (i = 2; i <= na; i++) printf " %-10s", sprintf("%.2fx", b / median(ps[j] " " a[i]))
      printf "   %s", it[ps[j] " " a[1]]; for (i = 2; i <= na; i++) printf " / %s", it[ps[j] " " a[i]]
      printf "\n"
    }

    # The tutorial as PETSc ships it is the baseline a user running it gets.
    printf "\nspeedup over manual (the tutorial as shipped)\n%-5s %-4s", "", "n"
    for (i = 3; i <= na; i++) printf " %-10s", a[i]
    printf "\n"
    for (j = 1; j <= np; j++) {
      b = median(ps[j] " " a[2]); printf "%s", label(ps[j])
      for (i = 3; i <= na; i++) printf " %-10s", sprintf("%.2fx", b / median(ps[j] " " a[i]))
      printf "\n"
    }
  }' "$RAW"
}
{ summarize 5 "solve (KSPSetUp + KSPSolve)"; summarize 7 "whole-program (PetscInitialize to PetscFinalize)"; } > "$RAW.summary"
cat "$RAW.summary" >> "$RAW"; cat "$RAW.summary"; rm -f "$RAW.summary"
