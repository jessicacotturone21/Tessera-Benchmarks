#!/usr/bin/env bash
#
# Ordinary least squares, b = (XᵀX)⁻¹ Xᵀy, from the paper's OpenBLAS case study
# (ols() in src/bench.c): one dgemm forms G = XᵀX, one dgesv solves G b = Xᵀy.
# The rule "if SPD(a), gesv -> posv" (L1 in the headers) turns the LU solve
# into Cholesky. The arms differ in where SPD(G) comes from:
#
#   rcbase    src/bench.c, -DTESSERA_NO_RULES: no rules, dgemm + dgesv (control)
#   stated    src/bench.c as in the paper: the program states FACT("SPD(G)")
#   derived   src/bench_cond.c: the program states only FACT("FullColumnRank(X)")
#             and G is `restrict`; src/tessera_openblas_cond.h adds to dgemm
#               tessera_guarantees("SPD(C) if FullColumnRank(A) && A == B && ...")
#               annotate("tessera_noescape=A,B,C")
#             and Tessera derives SPD(G) from the call itself
#
# Negative controls, each bench_cond.c with one change; all must keep dgesv:
#   neg_nofact      no FullColumnRank(X)
#   neg_norestrict  G not restrict
#   neg_noescape    the header without tessera_noescape (made from
#                   tessera_openblas_cond.h by build.sh)
#   neg_beta1       dgemm with beta = 1 (C = XᵀX + C: SPD no longer follows)
#   neg_xxt         X·Xᵀ (NoTrans, Trans) instead of XᵀX
#
# Every arm goes through the same reactant-clang + enzymexlamlir-opt pipeline
# (tessera_replay in env.sh). The build fails unless stated and derived call
# dposv (and not dgesv) in ols(), and rcbase and every negative call dgesv (and
# not dposv). The calls each ols() makes are written to results/build-<date>.txt.
#
#   ./build.sh      -> build/ols_<arm>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

OPENBLAS_LIB="${OPENBLAS_LIB:-openblas}"
require "reactant-clang" "${RC[0]}"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
require "OpenBLAS" "$OPENBLAS_DIR/lib"
# The program calls the scipy-openblas32 symbols (scipy_cblas_dgemm, ...).
[[ $OPENBLAS_LIB == scipy_openblas ]] ||
  { echo "this benchmark needs scipy-openblas32 (OPENBLAS_LIB=scipy_openblas), see README.md" >&2; exit 1; }
require "scipy-openblas32" "$OPENBLAS_DIR/lib/lib$OPENBLAS_LIB.so"

# The source arms differ from the file they were made from only in the lines
# that make the difference.
FACTS='FACT\("(SPD\(G\)|FullColumnRank\(X\))"\)'
same_but src/bench.c src/bench_cond.c "#include \"tessera_openblas(_cond)?\.h\"|double \*(restrict )?G,|$FACTS"
same_but src/bench_cond.c src/neg_nofact.c "$FACTS"
same_but src/bench_cond.c src/neg_norestrict.c 'double \*(restrict )?G,'
same_but src/bench_cond.c src/neg_noescape.c '#include "tessera_openblas_cond(_noesc)?\.h"'
same_but src/bench_cond.c src/neg_beta1.c 'scipy_cblas_dgemm\(RM, TR, NT, m, m, n, 1\.0, X, m, X, m, [01]\.0, G, m\);'
same_but src/bench_cond.c src/neg_xxt.c 'scipy_cblas_dgemm\(RM, (TR, NT|NT, TR), m, m, n,'
# The conditional header is the paper's header plus the guarantee and the
# noescape annotation on dgemm (ignoring line breaks and spaces).
cmp -s <(sed -e '/tessera_guarantees("SPD(C) if/,/annotate("tessera_noescape=A,B,C")))/d' \
             -e 's/tessera_readonly("A", "B"),$/tessera_readonly("A", "B")))/' src/tessera_openblas_cond.h | tr -d ' \n') \
       <(tr -d ' \n' < src/tessera_openblas.h) ||
  { echo "src/tessera_openblas_cond.h differs from src/tessera_openblas.h in more than the dgemm guarantee" >&2; exit 1; }

mkdir -p build results
# neg_noescape's header: the conditional header without the noescape annotation.
sed -e '/tessera_noescape=A,B,C/d' -e 's/beta == 0\.0"),$/beta == 0.0")))/' src/tessera_openblas_cond.h \
  > build/tessera_openblas_cond_noesc.h
grep -q 'tessera_noescape' build/tessera_openblas_cond_noesc.h && { echo "noescape not removed" >&2; exit 1; }
grep -q 'SPD(C) if FullColumnRank(A)' build/tessera_openblas_cond_noesc.h || { echo "guarantee lost" >&2; exit 1; }

FLAGS=(-O2 -std=gnu11 -Isrc -Ibuild "-I$OPENBLAS_DIR/include")
LIBS=("-L$OPENBLAS_DIR/lib" "-l$OPENBLAS_LIB" "-Wl,-rpath,$OPENBLAS_DIR/lib" -lm)
ARMS=(rcbase stated derived neg_nofact neg_norestrict neg_noescape neg_beta1 neg_xxt)
declare -A SRC=([rcbase]=src/bench.c [stated]=src/bench.c [derived]=src/bench_cond.c)
declare -A DEFS=([rcbase]=-DTESSERA_NO_RULES)
declare -A WANT=([rcbase]=dgesv [stated]=dposv [derived]=dposv)
for arm in "${ARMS[@]}"; do
  [[ $arm == neg_* ]] && SRC[$arm]=src/$arm.c WANT[$arm]=dgesv
done

LOG="results/build-$(date +%F).txt"
{
  echo "# built: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  for name in "${RC[0]}" "$ENZYMEXLA_OPT" "$MLIR_TRANSLATE"; do
    printf '#   %-20s %s  %s\n' "$(basename "$name")" "$(date -r "$name" '+%Y-%m-%d %H:%M')" "$name"
  done
  echo "# the calls in ols() after the Tessera passes (build/ols_<arm>.final.mlir)"
} > "$LOG"
pids=()
for arm in "${ARMS[@]}"; do   # in parallel, at most 4 at a time
  ( tessera_replay "build/ols_$arm" "${SRC[$arm]}" "${FLAGS[@]}" ${DEFS[$arm]:-} -- -O2 &&
    gcc "build/ols_$arm.o" -o "build/ols_$arm" "${LIBS[@]}" ) &
  pids+=($!)
  if (( ${#pids[@]} == 4 )); then for p in "${pids[@]}"; do wait "$p"; done; pids=(); fi
done
for p in "${pids[@]}"; do wait "$p"; done

fail=0
for arm in "${ARMS[@]}"; do
  [[ -x build/ols_$arm ]] || { echo "build/ols_$arm was not built (see build/ols_$arm.*.log)" >&2; exit 1; }
  body=$(awk '/llvm.func.*@ols\(/{p=1} p{print} p&&/^  }/{exit}' "build/ols_$arm.final.mlir")
  [[ -n $body ]] || { echo "no ols() in build/ols_$arm.final.mlir" >&2; exit 1; }
  calls=$(grep -o 'llvm.call [a-z ]*@[A-Za-z_0-9]*' <<< "$body" | sed 's/llvm.call [a-z ]*@//' | sort | uniq -c | xargs)
  want=${WANT[$arm]}; other=dposv; [[ $want == dposv ]] && other=dgesv
  if grep -q "@scipy_LAPACKE_$want(" <<< "$body" && ! grep -q "@scipy_LAPACKE_$other(" <<< "$body"; then
    ok="ok ($want)"
  else
    ok="WRONG: expected $want, not $other"; fail=1
  fi
  printf '  %-15s %-28s ols() calls: %s\n' "$arm" "$ok" "$calls" | tee -a "$LOG"
done
echo "  expected: stated, derived dposv; rcbase and every neg_* dgesv" | tee -a "$LOG"
((fail == 0)) || { echo "a solver check failed (see above)" >&2; exit 1; }
echo "  build log: $LOG"
