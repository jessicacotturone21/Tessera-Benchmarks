#!/usr/bin/env bash
#
# Fetches John Burkardt's stochastic_heat2d (C) into BURKARDT_DIR, from the
# jburkardt-c mirror at the commit the results were measured on. Only that one
# directory is checked out. The mirror's copy says GNU LGPL (Burkardt's site
# now distributes the same code under MIT); this repo keeps only a patch to it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
BURKARDT_DIR="${BURKARDT_DIR:-$ROOT/jburkardt-c}"
COMMIT=afff376e712b07088c09e729e8965cfe8d056eea
if [[ ! -d $BURKARDT_DIR/.git ]]; then
  git init -q "$BURKARDT_DIR"
  git -C "$BURKARDT_DIR" sparse-checkout set stochastic_heat2d
  git -C "$BURKARDT_DIR" fetch -q --depth 1 --filter=blob:none https://github.com/johannesgerer/jburkardt-c.git "$COMMIT"
  git -C "$BURKARDT_DIR" checkout -q FETCH_HEAD
fi
[[ $(git -C "$BURKARDT_DIR" rev-parse HEAD) == "$COMMIT" ]] || { echo "$BURKARDT_DIR is not at $COMMIT" >&2; exit 1; }
[[ -f $BURKARDT_DIR/stochastic_heat2d/stochastic_heat2d.c ]] || { echo "stochastic_heat2d missing" >&2; exit 1; }
echo "stochastic_heat2d at $COMMIT in $BURKARDT_DIR"
