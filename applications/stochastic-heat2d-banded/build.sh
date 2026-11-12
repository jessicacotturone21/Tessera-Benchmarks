#!/usr/bin/env bash
#
# Builds the arms of Burkardt's stochastic_heat2d test program (run setup.sh
# first) into build/. Every arm compiles the program's two files unchanged
# except as noted:
#
#   gxx      gcc, as written
#   rcbase   reactant-clang and the Tessera passes, no annotations (the control)
#   tessera  the same, with src/banded_tessera.h injected into stochastic_heat2d.c
#            by -include and enabled by -DBANDED_TESSERA: r8mat_fs becomes
#            tl_r8mat_fs_banded (band check every call, then dgbsv)
#   split    as tessera, with -DBANDED_SPLIT: r8mat_fs becomes tl_bandwidth +
#            tl_solve_in_band (the check as a pure op, hoistable)
#   manual   the same pipeline, src/manual.patch applied: dgbsv called by hand
#            with kl = ku = nx (src/manual_band.c), no check
#
# Then the derived microbenchmark src/amortize/repeat_rhs.c (one matrix, many
# right-hand sides), linked with rcbase's stochastic_heat2d.o, as rhs_<arm>:
# rcbase, tessera, manual, and hoist (the split rule, with tessera-hoist-invariant
# added to the pipeline after tessera-apply-pdl, as in the hoisting work); and
# the controls rcbase_change and hoist_change (-DCHANGE_A: the loop writes the
# matrix, so the check must stay in the loop).
#
# Each arm also gets a _dump binary (not timed) that writes every solution to
# $DUMP_FILE, for comparing arms at full precision (src/dump.c).
# Prints, per arm, the calls stochastic_heat2d makes after the passes.
set -euo pipefail

# tessera_replay, then the passes again with tessera-hoist-invariant inserted.
hoist_replay() {
  local out=$1
  tessera_replay "$@"
  [[ $out == /* ]] || out=$PWD/$out
  sed 's/tessera-apply-pdl,/tessera-apply-pdl,tessera-hoist-invariant,/' "$out.pipeline.txt" > "$out.pipeline.hoist.txt"
  grep -q tessera-hoist-invariant "$out.pipeline.hoist.txt" || { echo "cannot add the hoisting pass" >&2; return 1; }
  "$ENZYMEXLA_OPT" "$out.imported.mlir" --pass-pipeline="builtin.module($(cat "$out.pipeline.hoist.txt"))" \
    -o "$out.final.mlir" 2> "$out.final.err" || { tail -20 "$out.final.err" >&2; return 1; }
  "$MLIR_TRANSLATE" --mlir-to-llvmir "$out.final.mlir" -o "$out.ll" || return 1
  { grep -m1 '^target datalayout' "$out.reactant.ll"; grep -m1 '^target triple' "$out.reactant.ll"
    grep -v '^target datalayout\|^target triple' "$out.ll"; } > "$out.fixed.ll"
  DISABLE_REACTANT=1 "${RC[@]}" -O2 -march=native -c "$out.fixed.ll" -o "$out.o" > "$out.object.log" 2>&1 ||
    { tail -20 "$out.object.log" >&2; return 1; }
}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
BURKARDT_DIR="${BURKARDT_DIR:-$ROOT/jburkardt-c}"
P="$BURKARDT_DIR/stochastic_heat2d"
require "stochastic_heat2d (run setup.sh)" "$P/stochastic_heat2d.c"
require "OpenBLAS" "$OPENBLAS_DIR/lib"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
OPENBLAS_LIB="${OPENBLAS_LIB:-openblas}"
BLASDEF=(); [[ $OPENBLAS_LIB == scipy_openblas ]] && BLASDEF=(-DOPENBLAS_SCIPY_PREFIX)
FLAGS=(-O2 -march=native -std=gnu11 -I"$P" -Isrc "${BLASDEF[@]}")
LIBS=(-L"$OPENBLAS_DIR/lib" -l"$OPENBLAS_LIB" -Wl,-rpath,"$OPENBLAS_DIR/lib" -lm)

mkdir -p build
cp "$P/stochastic_heat2d.c" build/stochastic_heat2d.manual.c
patch -s build/stochastic_heat2d.manual.c src/manual.patch
gcc "${FLAGS[@]}" -c src/manual_band.c -o build/manual_band.o
gcc "${FLAGS[@]}" -c src/dump.c -o build/dump.o

# gxx
gcc "${FLAGS[@]}" -c "$P/stochastic_heat2d_prb.c" -o build/prb_gxx.o
gcc "${FLAGS[@]}" -Dstochastic_heat2d=stochastic_heat2d_dumped -c "$P/stochastic_heat2d_prb.c" -o build/prb_gxx_dump.o
gcc "${FLAGS[@]}" -c "$P/stochastic_heat2d.c" -o build/sh_gxx.o
gcc build/prb_gxx.o build/sh_gxx.o -o build/sh_gxx "${LIBS[@]}"
gcc build/prb_gxx_dump.o build/sh_gxx.o build/dump.o -o build/sh_gxx_dump "${LIBS[@]}"
echo "  built build/sh_gxx"

# The driver, through the same pipeline as the arms' solver file (no rule applies to it).
tessera_replay build/prb_rc "$P/stochastic_heat2d_prb.c" "${FLAGS[@]}" -- -O2 -march=native
tessera_replay build/prb_rc_dump "$P/stochastic_heat2d_prb.c" "${FLAGS[@]}" -Dstochastic_heat2d=stochastic_heat2d_dumped \
  -- -O2 -march=native

declare -A SRC=([rcbase]="$P/stochastic_heat2d.c" [tessera]="$P/stochastic_heat2d.c" [split]="$P/stochastic_heat2d.c"
                [manual]=build/stochastic_heat2d.manual.c)
declare -A DEFS=([rcbase]="" [tessera]="-include banded_tessera.h -DBANDED_TESSERA"
                 [split]="-include banded_tessera.h -DBANDED_TESSERA -DBANDED_SPLIT" [manual]="")
for arm in rcbase tessera split manual; do
  tessera_replay "build/sh_$arm" "${SRC[$arm]}" "${FLAGS[@]}" ${DEFS[$arm]} -- -O2 -march=native
  extra=(); [[ $arm == manual ]] && extra=(build/manual_band.o)
  gcc build/prb_rc.o "build/sh_$arm.o" "${extra[@]}" -o "build/sh_$arm" "${LIBS[@]}"
  gcc build/prb_rc_dump.o "build/sh_$arm.o" "${extra[@]}" build/dump.o -o "build/sh_${arm}_dump" "${LIBS[@]}"
  calls=$(awk '/llvm.func.*@stochastic_heat2d\(/{p=1} p{print} p&&/^  }/{exit}' "build/sh_$arm.final.mlir" |
          grep -o 'llvm.call [a-z ]*@[A-Za-z_0-9]*' | sed 's/llvm.call [a-z ]*@//' | sort | uniq -c | xargs)
  printf '  built build/sh_%-8s stochastic_heat2d calls: %s\n' "$arm" "$calls"
done
grep -q 'llvm.call @tl_r8mat_fs_banded' build/sh_tessera.final.mlir || { echo "the rule did not fire (tessera)" >&2; exit 1; }
grep -q 'llvm.call @tl_bandwidth' build/sh_split.final.mlir || { echo "the rule did not fire (split)" >&2; exit 1; }
! grep -q 'llvm.call @tl_' build/sh_rcbase.final.mlir || { echo "rcbase calls a helper" >&2; exit 1; }

# The derived microbenchmark.
H="-include banded_tessera.h -DBANDED_TESSERA"
declare -A RDEFS=([rcbase]="" [tessera]="$H" [manual]="-DMANUAL" [hoist]="$H -DBANDED_SPLIT"
                  [rcbase_change]="-DCHANGE_A" [hoist_change]="$H -DBANDED_SPLIT -DCHANGE_A")
for arm in rcbase tessera manual hoist rcbase_change hoist_change; do
  replay=tessera_replay; [[ $arm == hoist* ]] && replay=hoist_replay
  $replay "build/rhs_$arm" src/amortize/repeat_rhs.c "${FLAGS[@]}" ${RDEFS[$arm]} -- -O2 -march=native
  gcc "build/rhs_$arm.o" build/sh_rcbase.o build/manual_band.o -o "build/rhs_$arm" "${LIBS[@]}"
  calls=$(awk '/llvm.func.*@main\(/{p=1} p{print} p&&/^  }/{exit}' "build/rhs_$arm.final.mlir" |
          grep -o 'llvm.call [a-z ]*@[A-Za-z_0-9]*' | sed 's/llvm.call [a-z ]*@//' | sort | uniq -c | xargs)
  printf '  built build/rhs_%-13s main calls: %s\n' "$arm" "$calls"
done
# Where tl_bandwidth ended up: hoisted, it is in another block than the solve.
block_of() { awk -v f="$2" '/llvm.func.*@main\(/{p=1} p&&/^  \^bb/{b=$1} p&&index($0,"llvm.call @" f "("){print b} p&&/^  }/{exit}' "$1"; }
for arm in hoist hoist_change; do
  m=build/rhs_$arm.final.mlir
  [[ $(block_of $m tl_bandwidth) == "$(block_of $m tl_solve_in_band)" ]] && where=in-loop || where=hoisted
  echo "  rhs_$arm: tl_bandwidth $where"
  if [[ $arm == hoist && $where != hoisted ]]; then echo "the check was not hoisted" >&2; exit 1; fi
  if [[ $arm == hoist_change && $where != in-loop ]]; then
    echo "the check was hoisted out of a loop that writes the matrix" >&2; exit 1
  fi
done
