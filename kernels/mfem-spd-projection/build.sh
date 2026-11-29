#!/usr/bin/env bash
#
# Builds the two arms of spd_project_bench.cpp into build/:
#
#   src/fe_pos.stock.cpp    MFEM's fem/fe/fe_pos.cpp as it is
#   src/fe_pos.manual.cpp   the same file with its one DenseMatrixInverse
#                           constructor call given spd = true -- the rewrite a
#                           Tessera rule would make (it is not done through
#                           Tessera; see the README)
#
#   ./build.sh     -> build/spd_project_bench_{stock,manual}
#
# Both with MFEM's own compiler and flags (config/config.mk: g++ -O3
# -std=c++17); the driver and the rest of libmfem.a are shared. The copies are
# compiled with MFEM's fem/fe as a quote-include directory, so their relative
# includes resolve exactly as the original's do.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

# MFEM with LAPACK ($MFEM_LAPACK_DIR), headers and fe_pos.cpp from $MFEM_DIR (env.sh).
require "libmfem.a" "$MFEM_LAPACK_DIR/libmfem.a"
FLAGS=(-O3 -std=c++17 -I"$MFEM_DIR" "-DMFEM_CONFIG_FILE=\"$MFEM_LAPACK_DIR/config/_config.hpp\"")
cmp -s src/fe_pos.stock.cpp "$MFEM_DIR/fem/fe/fe_pos.cpp" ||
  echo "warning: src/fe_pos.stock.cpp is no longer MFEM's fem/fe/fe_pos.cpp; recopy it and redo the manual edit" >&2
same_but src/fe_pos.stock.cpp src/fe_pos.manual.cpp 'DenseMatrixInverse pos_mass_inv\(pos_mass'
echo "  stock -> manual:"; diff src/fe_pos.stock.cpp src/fe_pos.manual.cpp | sed 's/^/    /' || true

mkdir -p build
g++ "${FLAGS[@]}" -c src/spd_project_bench.cpp -o build/spd_project_bench.o
for arm in stock manual; do
  g++ "${FLAGS[@]}" -iquote "$MFEM_DIR/fem/fe" -c "src/fe_pos.$arm.cpp" -o "build/fe_pos_$arm.o"
  # The arm's fe_pos.o first: it defines every symbol libmfem.a's fe_pos.o
  # would, so that member is never pulled in.
  g++ build/spd_project_bench.o "build/fe_pos_$arm.o" -L"$MFEM_LAPACK_DIR" -lmfem \
    -L"$OPENBLAS_DIR/lib" -lopenblas -Wl,-rpath,"$OPENBLAS_DIR/lib" -lrt -lm \
    -o "build/spd_project_bench_$arm"
  echo "  built build/spd_project_bench_$arm"
done
