#!/usr/bin/env bash
#
# Times the arms built by build.sh: whole-program wall time, best of $RUNS
# (default 3), the arms interleaved within each run, single-threaded and pinned
# to CPU $CPU (taskset). Every arm must print the same output. The sizes are
# those of the first measurements (stdlib-bench/out/times2.txt).
#
#   ./run.sh [program ...]    default: all; writes results/<date>.txt
#
# Speedup = rcbase / tessera. plain (clang without the MLIR pipeline, the
# baseline of the first measurements) is reported as plain / tessera.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
RUNS="${RUNS_BEST:-3}"
for b in s1_sorted_lookup s1b_hoisted_check s3_set_algebra s6_heap s7_hash_index; do
  [[ -x build/${b}_tessera ]] || { echo "run ./build.sh first" >&2; exit 1; }
done
mkdir -p results
RES="results/$(date +%F).txt"
{
  tessera_stamp
  # The checkouts the binaries above come from, when they live outside $ROOT:
  # the Reactant tree of REACTANT_BIN, and the Enzyme-JAX its workspace.bzl
  # points at (the binary may predate the checkout's current commit).
  rx=$(cd "$REACTANT_BIN/.." 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null || true)
  if [[ -n $rx ]]; then
    printf '#   %-20s %s %s\n' "Reactant ($rx)" "$(git -C "$rx" rev-parse --short=12 HEAD)" "$(git -C "$rx" branch --show-current)"
    ex=$(sed -n 's/^OVERRIDE_ENZYMEXLA_PATH = "\(.*\)"/\1/p' "$rx/enzyme/workspace.bzl" 2>/dev/null || true)
    [[ -n $ex && -d $ex ]] && printf '#   %-20s %s %s, +%s modified, HEAD dated %s\n' "Enzyme-JAX ($ex)" \
      "$(git -C "$ex" rev-parse --short=12 HEAD)" "$(git -C "$ex" branch --show-current)" \
      "$(git -C "$ex" status --short --untracked-files=no | wc -l)" "$(git -C "$ex" log -1 --format=%ci)"
  fi
  echo "# protocol: whole-program wall time, best of $RUNS runs per arm, arms interleaved," \
       "taskset -c $CPU, outputs compared across arms"
  echo "# uptime before: $(uptime)"
} > "$RES"
tessera_wait_quiet
taskset -c "$CPU" python3 - "$RUNS" "$@" <<'EOF' | tee -a "$RES"
import subprocess, sys, time
runs, only = int(sys.argv[1]), set(sys.argv[2:])
CASES = [
  ('s1_sorted_lookup',       [['1000', '100000'], ['100000', '10000'], ['1000000', '1000']]),
  ('s1_sorted_lookup_kill',  [['100000', '10000']]),
  ('s1b_hoisted_check',      [['1000', '100000'], ['100000', '10000'], ['1000000', '1000']]),
  ('s1b_hoisted_check_kill', [['1000', '100000'], ['100000', '2000']]),
  ('s3_set_algebra',         [['20000'], ['50000']]),
  ('s3_set_algebra_kill',    [['20000']]),
  ('s6_heap',                [['1000000'], ['10000000']]),
  ('s7_hash_index',          [['10000', '10000'], ['100000', '1000']]),
  ('s7_hash_index_kill',     [['10000', '1000']]),
]
ARMS = ['rcbase', 'tessera', 'plain']
print('# raw: program size arm seconds...; then the table (best of each arm)')
table = []
for name, sizes in CASES:
    if only and name.replace('_kill', '') not in only and name not in only: continue
    for args in sizes:
        t = {a: [] for a in ARMS}; outs = {a: set() for a in ARMS}
        for _ in range(runs):
            for a in ARMS:
                s = time.perf_counter()
                r = subprocess.run(['build/%s_%s' % (name, a)] + args, capture_output=True, text=True, timeout=600)
                t[a].append(time.perf_counter() - s)
                if r.returncode: sys.exit('%s_%s failed' % (name, a))
                outs[a].add(r.stdout.strip())
        for a in ARMS:
            print('# %-24s %-15s %-8s %s' % (name, ' '.join(args), a, ' '.join('%.4f' % x for x in t[a])))
        allouts = set().union(*outs.values())
        b = {a: min(t[a]) for a in ARMS}
        table.append((name, ' '.join(args), b['rcbase'], b['tessera'], b['rcbase'] / b['tessera'],
                      b['plain'], b['plain'] / b['tessera'],
                      'same' if len(allouts) == 1 else 'DIFFERENT: ' + ' | '.join(sorted(allouts))))
        sys.stdout.flush()
print('%-24s %-15s %9s %9s %8s %9s %10s  %s' % ('program', 'size', 'rcbase s', 'tessera s', 'speedup',
                                                 'plain s', 'plain/tes', 'output'))
for row in table:
    print('%-24s %-15s %9.4f %9.4f %7.2fx %9.4f %9.2fx  %s' % row)
EOF
echo "# uptime after: $(uptime)" | tee -a "$RES"
