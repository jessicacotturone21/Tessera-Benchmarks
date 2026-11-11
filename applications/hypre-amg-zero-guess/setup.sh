#!/usr/bin/env bash
#
# Fetches LLNL's AMG proxy app (hypre's BoomerAMG with PCG) at the commit the
# results were measured on into AMG_DIR and builds it sequentially with gcc
# (no MPI, no OpenMP). AMG is LGPL-2.1; this repo keeps only patches to it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
COMMIT=3ada8a128e311543e84d9d66344ece77924127a8
if [[ ! -d $AMG_DIR/.git ]]; then
  git init -q "$AMG_DIR"
  git -C "$AMG_DIR" fetch -q --depth 1 https://github.com/LLNL/AMG.git "$COMMIT"
  git -C "$AMG_DIR" checkout -q FETCH_HEAD
fi
cd "$AMG_DIR"
sed -i 's/^CC = .*/CC = gcc/; s/^INCLUDE_CFLAGS = .*/INCLUDE_CFLAGS = -O2 -DHYPRE_SEQUENTIAL=1/; s/^INCLUDE_LFLAGS = .*/INCLUDE_LFLAGS = -lm/' \
  Makefile.include
make -j"${JOBS:-8}" > make.log 2>&1 || { tail -20 make.log >&2; exit 1; }
[[ -x test/amg ]] || { echo "test/amg was not built" >&2; exit 1; }
echo "AMG $COMMIT built in $AMG_DIR"
