#!/usr/bin/env bash
#
# Builds src/heat.c (implicit 1-D heat equation, dgesv every time step on a
# fresh copy of an unchanged matrix) and its two controls into build/:
#
#   heat_gxx                 gcc, as written (shows rcbase is not slow)
#   heat_rcbase              reactant-clang and the Tessera passes, with
#                            src/tessera_factor.h injected but off (no define)
#   heat_tessera             -DTESSERA_FACTOR, and tessera-hoist-invariant added
#                            to the pipeline after tessera-apply-pdl: dgesv
#                            becomes tl.factor (pure) + tl.solve_factored +
#                            free, and the factorization leaves the loop
#   heat_change_a_{rcbase,tessera}
#                            -DCHANGE_A: the loop writes A[0] every step, so the
#                            factorization must stay in the loop
#   heat_two_matrices_{rcbase,tessera}
#                            -DTWO_MATRICES: the loop alternates between two
#                            matrices, so the factorization must stay in the loop
#
# Fails unless, in run() after the full pipeline, tl_factor and free are outside
# the block that calls tl_solve_factored (the loop body) in heat_tessera, and in
# the same block in both controls; and unless the rcbase arms call dgesv and no
# tl_ helper. The structured IR right after tessera-hoist-invariant (loops still
# scf/affine) is kept as a second view. The evidence goes to
# results/build-<date>.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
require "OpenBLAS" "$OPENBLAS_DIR/lib"
require "reactant-clang" "${RC[0]}"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
OPENBLAS_LIB="${OPENBLAS_LIB:-openblas}"
BLASDEF=(); [[ $OPENBLAS_LIB == scipy_openblas ]] && BLASDEF=(-DOPENBLAS_SCIPY_PREFIX)
FLAGS=(-O2 -std=gnu11 -I"$HERE/src" -I"$OPENBLAS_DIR/include" "${BLASDEF[@]}")
LIBS=(-L"$OPENBLAS_DIR/lib" -l"$OPENBLAS_LIB" -Wl,-rpath,"$OPENBLAS_DIR/lib" -lm)
mkdir -p build results
EVID=results/build-$(date +%F).txt

# Runs ENZYMEXLA_OPT with tessera-hoist-invariant inserted after
# tessera-apply-pdl, so tessera_replay can be reused unchanged
# (as in applications/graphviz-neato-uniform-bfs).
cat > build/opt-hoist.sh <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do args+=("\${a/tessera-apply-pdl,/tessera-apply-pdl,tessera-hoist-invariant,}"); done
exec "$ENZYMEXLA_OPT" "\${args[@]}"
EOF
chmod +x build/opt-hoist.sh

gcc "${FLAGS[@]}" src/heat.c -o build/heat_gxx "${LIBS[@]}"
echo "  built build/heat_gxx"

declare -A PDEF=([heat]="" [heat_change_a]="-DCHANGE_A" [heat_two_matrices]="-DTWO_MATRICES")
for prog in heat heat_change_a heat_two_matrices; do
  for arm in rcbase tessera; do
    out=build/${prog}_$arm
    opt=$ENZYMEXLA_OPT
    defs=(${PDEF[$prog]})
    if [[ $arm == tessera ]]; then opt=$HERE/build/opt-hoist.sh; defs+=(-DTESSERA_FACTOR); fi
    ENZYMEXLA_OPT=$opt tessera_replay "$out" src/heat.c "${FLAGS[@]}" -include "$HERE/src/tessera_factor.h" \
      "${defs[@]}" -- -O2
    gcc "$out.o" -o "$out" "${LIBS[@]}"
    echo "  built $out"
  done
done

# run() after the full pipeline: its basic blocks and the calls in each.
run_body() { awk '/llvm.func .*@run\(/{p=1} p{print} p&&/^  }/{exit}' "$1"; }
block_of() {  # block_of <final.mlir> <callee>: the block label(s) that call it
  run_body "$1" | awk -v f="$2" '/^  \^bb/{b=$1} index($0, "llvm.call @" f "("){print b ? b : "^bb0"}'
}
(
tessera_stamp
echo "# pipeline (reactant-clang's, as tessera_replay reads it; the tessera arms add tessera-hoist-invariant after tessera-apply-pdl):"
echo "#   $(cat build/heat_rcbase.pipeline.txt)"
echo
fail=0
for prog in heat heat_change_a heat_two_matrices; do
  for arm in rcbase tessera; do
    f=build/${prog}_$arm.final.mlir
    echo "== ${prog}_$arm: run() after the pipeline (blocks, branches, calls)"
    run_body "$f" | grep -E '^  \^bb|llvm\.(call|br|cond_br) |llvm.intr.memcpy' |
      sed -E 's/ : \(.*$//; s/<\{arg_attrs.*$//; s/^ +/  /'
    if [[ $arm == rcbase ]]; then
      if grep -q 'llvm.call @tl_' "$f" || ! run_body "$f" | grep -q 'LAPACKE_dgesv('; then
        echo "  FAIL: rcbase must call dgesv and no tl_ helper"; fail=1
      else echo "  check: dgesv in run(), no tl_ helper"; fi
      continue
    fi
    fb=$(block_of "$f" tl_factor) sb=$(block_of "$f" tl_solve_factored) rb=$(block_of "$f" free)
    if [[ -z $fb || -z $sb || -z $rb ]] || run_body "$f" | grep -q 'LAPACKE_dgesv('; then
      echo "  FAIL: the rule did not fire (tl_factor '$fb', tl_solve_factored '$sb', free '$rb')"; fail=1; continue
    fi
    [[ $fb != "$sb" && $rb != "$sb" ]] && where=hoisted || where=in-loop
    echo "  check: tl_factor in $fb, tl_solve_factored in $sb, free in $rb -> factorization $where"
    if [[ $prog == heat && $where != hoisted ]]; then echo "  FAIL: the factorization was not hoisted"; fail=1; fi
    if [[ $prog != heat && $where != in-loop ]]; then echo "  FAIL: the factorization was hoisted in a control"; fail=1; fi
    # The same, before lowering: right after tessera-hoist-invariant.
    p=$(sed 's/tessera-apply-pdl,/tessera-apply-pdl,tessera-hoist-invariant,/' "build/${prog}_$arm.pipeline.txt")
    "$ENZYMEXLA_OPT" "build/${prog}_$arm.imported.mlir" -o "build/${prog}_$arm.hoisted.mlir" \
      --pass-pipeline="builtin.module(${p%%tessera-hoist-invariant*}tessera-hoist-invariant)" 2>/dev/null
    echo "  right after tessera-hoist-invariant, run() in order:"
    run_body "build/${prog}_$arm.hoisted.mlir" | grep -oE '(affine|scf)\.(for|while|yield)|"llvm.intr.memcpy"|tessera.call @[a-z_.]+' |
      sed 's/^/    /'
  done
done
exit $fail
) > "$EVID" 2>&1 || { cat "$EVID"; echo "build check FAILED (see $EVID)" >&2; exit 1; }
grep -E '^== |check:' "$EVID"
echo "  build check passed; evidence in $EVID"
