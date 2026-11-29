#!/usr/bin/env bash
#
# Runs every benchmark's run.sh, one after another (they share CPU's chiplet,
# so never two at once), with the protocol in env.sh. Each run.sh writes its
# own results/<date>_<time>.txt; this script keeps each one's terminal output
# in LOGS/<name>.log and a line per benchmark (exit status, minutes) in
# LOGS/summary.txt. A failing benchmark is logged and the next one starts.
# MFEM's three modes come last: they take hours.
#
# To outlive the session:
#   setsid nohup ./run_all.sh > /dev/null 2>&1 < /dev/null &
# Run a subset by naming them: ./run_all.sh demos/ridge-regression kernels/mpfr-rewrites
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
LOGS="${LOGS:-$ROOT/tessera-bench-deps/run-logs/$(date +%F_%H%M%S)}"
mkdir -p "$LOGS"

ALL=(
  demos/sorted-vector-lookup demos/ridge-regression demos/three-library-interop demos/polynomial-certify
  kernels/mpfr-rewrites kernels/lapack-inverse-to-solve kernels/mfem-dense-matrix kernels/mfem-spd-projection
  kernels/opencv-levmarq-cholesky kernels/psi4-exchange-syrk kernels/openblas-linnea kernels/libmesh-dual-coeffs
  kernels/exaconstit-defgrad kernels/exaconstit-solver-dispatch kernels/exaconstit-symmetric-btcb
  applications/gawk-pow-to-sqrt applications/sollya-interval-mul applications/imagemagick-emboss-sparse
  applications/stochastic-heat2d-banded applications/graphviz-neato-uniform-bfs applications/hypre-amg-zero-guess
  applications/opencv-mcc-box-filter applications/petsc-bench-kspsolve applications/petsc-ksp-tutorials
  applications/petiga-poisson3d
  "applications/mfem-quadrature abs-l1-jacobi" "applications/mfem-quadrature mg-abs-l1-jacobi"
  "applications/mfem-quadrature examples"
)
(($#)) && ALL=("$@")

{ tessera_stamp; echo "# run_all.sh: ${#ALL[@]} benchmarks, logs in $LOGS"; } > "$LOGS/summary.txt"
for b in "${ALL[@]}"; do
  read -r dir mode <<< "$b"
  name=${dir##*/}${mode:+-$mode}
  start=$(date +%s)
  echo "$(date '+%F %H:%M:%S') start $name" >> "$LOGS/summary.txt"
  (cd "$HERE/$dir" && ./run.sh $mode) > "$LOGS/$name.log" 2>&1 < /dev/null
  status=$?
  printf '%s done  %-40s exit %d, %d min\n' "$(date '+%F %H:%M:%S')" "$name" "$status" \
    $(( ($(date +%s) - start) / 60 )) >> "$LOGS/summary.txt"
done
echo "$(date '+%F %H:%M:%S') all finished" >> "$LOGS/summary.txt"
