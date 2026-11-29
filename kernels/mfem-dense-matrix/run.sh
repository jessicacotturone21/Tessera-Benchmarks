#!/usr/bin/env bash
#
# Runs the experiments built by build.sh, each with its own default
# arguments (see the top of each source file), pinned to CPU $CPU.
#
#   ./run.sh [experiment ...]
#       default: mfem_defgrad_kernel mfem_invert_gate mfem_invert_tiers
#                mfem_kernel_headroom mfem_spd_factor mfem_rap_fusion
#
# mfem_defgrad_kernel runs in all three arms (gxx, rcbase, annotated); the
# others are g++ only. Each experiment prints its own table; the output goes
# to results/<date>_<experiment>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

EXPS=("$@")
[[ ${#EXPS[@]} -gt 0 ]] || EXPS=(mfem_defgrad_kernel mfem_invert_gate mfem_invert_tiers
                                 mfem_kernel_headroom mfem_spd_factor mfem_rap_fusion)
mkdir -p results
for exp in "${EXPS[@]}"; do
  arms=(gxx); [[ $exp == mfem_defgrad_kernel ]] && arms=(gxx rcbase annotated)
  out="results/$(date +%F_%H%M%S)_$exp.txt"
  { tessera_header; echo "# $exp, $(date), CPU $CPU, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee "$out"
  tessera_wait_quiet | tee -a "$out"
  for arm in "${arms[@]}"; do
    [[ -x build/${exp}_$arm ]] || { echo "run ./build.sh first" >&2; exit 1; }
    echo "== $arm ==" | tee -a "$out"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" "build/${exp}_$arm" | tee -a "$out"
  done
done
