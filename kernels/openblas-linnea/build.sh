#!/usr/bin/env bash
#
# Builds src/bench.c (five programs that call only OpenBLAS's general routines
# dgemm, dgemv and dgesv) in four arms, into build/:
#
#   base      reactant-clang without the Tessera pipeline (DISABLE_REACTANT=1)
#   tessera   the Tessera pipeline with src/tessera_openblas.h's rules and the
#             programs' stated facts
#   norules   the pipeline, rules removed (-DTESSERA_NO_RULES): the round trip alone
#   nofacts   the pipeline and rules, stated facts removed (-DNO_FACTS)
#
# All at -O2, against the scipy-openblas32 wheel's unmodified binary
# (SCIPY_OPENBLAS_DIR; its symbols carry a scipy_ prefix). The Tessera arms go
# through tessera_replay (env.sh). Prints, per arm, the OpenBLAS and helper
# calls each program makes after the passes, and fails if the rewrites are not
# the expected ones.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "scipy-openblas32" "$SCIPY_OPENBLAS_DIR/lib/libscipy_openblas.so" \
  "run setup_scipy_openblas.sh at the top of the repository, or set SCIPY_OPENBLAS_DIR"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
FLAGS=(-O2 -std=gnu11 -Isrc -I"$SCIPY_OPENBLAS_DIR/include")
LIBS=(-L"$SCIPY_OPENBLAS_DIR/lib" -lscipy_openblas -Wl,-rpath,"$SCIPY_OPENBLAS_DIR/lib" -lm)

mkdir -p build
DISABLE_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" src/bench.c -o build/bench_base "${LIBS[@]}"
DISABLE_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" src/posv_vs_gesv.c -o build/posv_vs_gesv "${LIBS[@]}"
echo "  built build/bench_base, build/posv_vs_gesv"

declare -A DEFS=([tessera]="" [norules]="-DTESSERA_NO_RULES" [nofacts]="-DNO_FACTS")
calls() { # the calls function $2 makes in the binary build/bench_$1 (after LLVM)
  objdump -d --no-show-raw-insn "build/bench_$1" | awk -v f="<$2>:" '$2 == f {p=1; next} p && /^$/ {exit} p' |
    grep -o 'call.*<[^>]*>' | sed 's/.*<//; s/>//; s/@plt//; s/^scipy_//; s/^LAPACKE_//; s/^cblas_//' |
    grep -v '^__tessera_fact_' | sort | uniq -c | awk '{printf "%s%s", sep, $2 ($1 > 1 ? "x" $1 : ""); sep=" "}'
}
for arm in tessera norules nofacts; do
  tessera_replay "build/bench_$arm" src/bench.c "${FLAGS[@]}" ${DEFS[$arm]} -- -O2
  DISABLE_REACTANT=1 "${RC[@]}" "build/bench_$arm.o" -o "build/bench_$arm" "${LIBS[@]}"
  echo "  built build/bench_$arm"
done
for arm in base norules nofacts tessera; do
  for p in ols gls opt tri diag; do printf '  %-8s %-5s %s\n' "$arm" "$p" "$(calls $arm $p)"; done
done

# The expected calls: every eligible call rewritten with the facts, with no
# run-time guard left (the guards' conditions fold to true and LLVM removes the
# fallback); only L3 (dgemm -> dsyrk) without the facts; none without rules.
# tl_diagsv is inlined into diag. (base also calls an empty __tessera_fact_N
# per stated fact, left out here.)
expect() {
  local got; got=$(calls "$1" "$2")
  [[ $got == "$3" ]] || { echo "bench_$1 $2: calls '$got', expected '$3'" >&2; exit 1; }
}
expect tessera ols  "dgemv dposv dsyrk tl_symmetrize"
expect tessera gls  "dgemm dgemv dposvx2 memcpyx4"
expect tessera opt  "dgemm dgemv dposv memcpyx2 tl_dgmm"
expect tessera tri  "dlacpy dtrmm dtrtrs memcpy"
expect tessera diag "memcpy"
expect nofacts ols  "dgemv dgesv dsyrk tl_symmetrize"
for p in ols gls opt tri diag; do
  [[ $p == ols ]] || expect nofacts $p "$(calls base $p)"
  expect norules $p "$(calls base $p)"
done
echo "  rewrites as expected"
