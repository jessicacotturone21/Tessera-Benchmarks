#!/usr/bin/env bash
#
# Fetches Graphviz at a pinned commit into GRAPHVIZ_DIR (default
# $ROOT/graphviz) and builds a static `dot` with gcc into GRAPHVIZ_BUILD
# (default $GRAPHVIZ_DIR/build), as Graphviz's CMake release build does
# (-O3, LTO). build.sh links every arm from this build's objects. No changes
# to the tree: the arms' changes are applied to copies of one file.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${TESSERA_ENV:-$HERE/../../env.sh}"
GV=${GRAPHVIZ_DIR:-$ROOT/graphviz}
GVB=${GRAPHVIZ_BUILD:-$GV/build}
COMMIT=6752fbc59ad8994f4498702d5162a147b49fc5c7  # main, 2026-11-10
if [[ ! -d $GV/.git ]]; then
  git init -q "$GV"
  git -C "$GV" fetch -q --depth 1 https://gitlab.com/graphviz/graphviz.git "$COMMIT"
  git -C "$GV" checkout -q FETCH_HEAD
fi
[[ $(git -C "$GV" rev-parse HEAD) == "$COMMIT" ]] || { echo "$GV is not at $COMMIT" >&2; exit 1; }
cmake -S "$GV" -B "$GVB" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DENABLE_LTDL=OFF \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ > "$GVB.cmake.log" 2>&1 ||
  { tail -20 "$GVB.cmake.log" >&2; exit 1; }
ninja -C "$GVB" -j"${JOBS:-4}" cmd/dot/dot > "$GVB.ninja.log" 2>&1 || { tail -20 "$GVB.ninja.log" >&2; exit 1; }
echo "Graphviz $COMMIT built in $GVB"
