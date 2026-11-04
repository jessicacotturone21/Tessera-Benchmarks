#!/usr/bin/env bash
#
# Builds the headroom measurement for
#
#   blas.gemv(y, lapack.getri(lapack.getrf(a)), x)  ->  lapack.gesv(a, x)
#
# i.e. inv(A) @ b -> solve(A, b), into build/:
#
#   ./build.sh     -> build/lapack_inv_solve_simple_gxx
#
# Only the gcc arm: it times both paths in one binary, so the headroom is
# measurable without Tessera. The Tessera arm is blocked -- see the README:
# the rule's annotations need an "array whose length is argument k" that the
# annotation language cannot say. src/lapack_inv_solve_bench.c (the fuller
# version, conditioning sweep and backward error) and src/tessera_lapack.{c,h}
# are kept for when it can.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

require "OpenBLAS" "$OPENBLAS_DIR/lib"
mkdir -p build
gcc -O2 -march=native -Isrc "-I$OPENBLAS_DIR/include" src/lapack_inv_solve_simple.c \
  -L"$OPENBLAS_DIR/lib" -lopenblas -Wl,-rpath,"$OPENBLAS_DIR/lib" -lm -o build/lapack_inv_solve_simple_gxx
echo "  built build/lapack_inv_solve_simple_gxx"
