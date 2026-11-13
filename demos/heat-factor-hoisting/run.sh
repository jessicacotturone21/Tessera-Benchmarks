#!/usr/bin/env bash
#
# Times every arm from build.sh at three sizes (n unknowns, time steps):
# 500 100, 1000 50, 2000 20. Each run is pinned to CPU (env.sh) with one BLAS
# thread (set on the command only, so the stamp's nproc is the machine's); the time is the program's own timer around run() (the time loop), so
# it includes tl_factor wherever it ended up. BEST_OF runs per arm (default 3),
# arms interleaved within each run, every raw time kept; the table reports the
# best. Checksums (sum of u[i] * (i + 1) at the end) are compared between rcbase
# and tessera of each program: they differ by rounding, because tessera solves
# with Cholesky where dgesv uses LU. Writes results/<date>.txt.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
BEST_OF="${BEST_OF:-3}"
ARMS=(heat_gxx heat_rcbase heat_tessera heat_change_a_rcbase heat_change_a_tessera
      heat_two_matrices_rcbase heat_two_matrices_tessera)
for arm in "${ARMS[@]}"; do require "$arm (run build.sh)" "build/$arm"; done
mkdir -p results
out=results/$(date +%F).txt
# The toolchain's commits: the Reactant checkout REACTANT_BIN is in, and the
# Enzyme-JaX its workspace.bzl points at.
toolchain() {
  local r e
  r=$(cd "$REACTANT_BIN/../.." 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null) || return 0
  echo "#   Reactant             $(git -C "$r" rev-parse --short=12 HEAD) ($r)"
  e=$(sed -n 's/^OVERRIDE_ENZYMEXLA_PATH = "\(.*\)"/\1/p' "$r/enzyme/workspace.bzl" 2>/dev/null)
  [[ -n $e ]] && echo "#   Enzyme-JaX           $(git -C "$e" rev-parse --short=12 HEAD)" \
    "+$(git -C "$e" status --short --untracked-files=no | wc -l) modified ($e)"
}
{
tessera_stamp
toolchain
echo "# OpenBLAS: $OPENBLAS_DIR/lib, -l$OPENBLAS_LIB, OPENBLAS_NUM_THREADS=1"
echo "# protocol: best of $BEST_OF runs per arm, arms interleaved, taskset -c $CPU; each run waits for load < $MAX_LOAD"
echo "# uptime before: $(uptime)"
for size in "500 100" "1000 50" "2000 20"; do
  for ((r = 1; r <= BEST_OF; r++)); do
    tessera_wait_quiet
    for arm in "${ARMS[@]}"; do
      line=$(OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c "$CPU" "build/$arm" $size)
      echo "raw $arm run $r $line"
    done
  done
done
echo "# uptime after: $(uptime)"
} 2>&1 | tee "$out.raw"
grep -v '^raw ' "$out.raw" > "$out"
python3 - "$out.raw" >> "$out" <<'PY'
import re, sys
best, sums = {}, {}
for l in open(sys.argv[1]):
    m = re.match(r'raw (\S+) run \d+ heat n=(\d+) steps=(\d+) time_s=(\S+) checksum=(\S+)', l)
    if not m:
        continue
    arm, n, steps, t, c = m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4)), m.group(5)
    best.setdefault((arm, n, steps), []).append(t)
    sums.setdefault((arm, n, steps), set()).add(c)
sizes = sorted({(n, s) for (_, n, s) in best})
print()
print('best of each (every raw time is at the end):')
print('%-14s %-10s %10s %10s %8s %22s %22s %10s' % ('program', 'n steps', 'rcbase s', 'tessera s', 'speedup',
      'checksum rcbase', 'checksum tessera', 'rel diff'))
worst = 0
for prog in ('heat', 'heat_change_a', 'heat_two_matrices'):
    for n, s in sizes:
        rb, tb = min(best[(prog + '_rcbase', n, s)]), min(best[(prog + '_tessera', n, s)])
        cr, ct = sums[(prog + '_rcbase', n, s)], sums[(prog + '_tessera', n, s)]
        assert len(cr) == 1 and len(ct) == 1, 'checksum changed between runs of one arm'
        cr, ct = next(iter(cr)), next(iter(ct))
        rel = abs(float(cr) - float(ct)) / abs(float(cr))
        worst = max(worst, rel)
        print('%-14s %-10s %10.4f %10.4f %7.2fx %22s %22s %10.2e' % (prog[5:] or 'base', '%d %d' % (n, s), rb, tb,
              rb / tb, cr, ct, rel))
print('max relative checksum difference, rcbase vs tessera: %.2e' % worst)
for n, s in sizes:
    g, r = min(best[('heat_gxx', n, s)]), min(best[('heat_rcbase', n, s)])
    c = sums[('heat_gxx', n, s)] == sums[('heat_rcbase', n, s)]
    print('gxx %d %d: %.4f s (rcbase / gxx %.2f), checksum %s rcbase' % (n, s, g, r / g, 'same as' if c else 'DIFFERS from'))
PY
echo >> "$out"
grep "^raw " "$out.raw" >> "$out"
rm "$out.raw"
grep -v '^raw ' "$out" | grep -v '^#   '
