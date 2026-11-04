#!/usr/bin/env bash
#
# Runs Sollya's tool test scripts (tests-tool/check*.sollya) on each arm built
# by build.sh and compares the output with the reference and between
# arms. check024 and check029 need the libraryexample plugin, which needs a PIC
# libmpfr.a, so they are skipped.
#
#   ./check.sh      -> build/checks/<script>.<arm>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
ARMS=(rcbase tessera)
B="$PWD/build"
O="$B/checks"
T="$SOLLYA_DIR/tests-tool"

rm -rf "$O"; mkdir -p "$O"
scripts=$(cd "$T" && ls check*.sollya | grep -v -e check024 -e check029)

# Sollya ends these scripts with status 3 even when all is well, so only a
# timeout (124) or a signal (>128) is reported here; the output is compared below.
run() {
  local s=0
  GNUTERM=unknown timeout 600 "$B/sollya-$2" < "$1" > "$O/$1.$2" 2>&1 || s=$?
  [[ $s == 124 || $s -gt 128 ]] && echo "$2: $1 exited with $s"
  return 0
}
export -f run; export B O
cd "$T"
for a in "${ARMS[@]}"; do
  echo "$scripts" | xargs -P16 -I{} bash -c 'run "$@"' _ {} "$a"
done

n=0; bad=0
for f in $scripts; do
  for a in "${ARMS[@]}"; do
    cmp -s "$O/$f.$a" "$f.reference" || { echo "$a differs from the reference: $f"; bad=1; }
  done
  cmp -s "$O/$f.${ARMS[0]}" "$O/$f.${ARMS[1]}" || { echo "arms differ: $f"; bad=1; }
  n=$((n + 1))
done
echo "$n scripts, $([[ $bad == 0 ]] && echo 'all match' || echo 'MISMATCHES above')"
exit $bad
