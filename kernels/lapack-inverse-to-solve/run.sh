#!/usr/bin/env bash
#
# Runs the headroom measurement built by build.sh: inv+gemv against gesv, in
# one binary, single-threaded OpenBLAS (threading parallelizes getri and gesv
# to different degrees), pinned to CPU $CPU.
#
#   ./run.sh [rounds]      default 3
#
# Output goes to results/<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

ROUNDS="${1:-$RUNS}"
[[ -x build/lapack_inv_solve_simple_gxx ]] || { echo "run ./build.sh first" >&2; exit 1; }
mkdir -p results
RAW="results/$(date +%F_%H%M%S).txt"
{ tessera_header; echo "# lapack_inv_solve_simple, $(date), CPU $CPU, $ROUNDS rounds, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$RAW"
for ((r = 1; r <= ROUNDS; r++)); do
  tessera_wait_quiet | tee -a "$RAW"
  echo "== round $r ==" | tee -a "$RAW"
  OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" build/lapack_inv_solve_simple_gxx | tee -a "$RAW"
done
