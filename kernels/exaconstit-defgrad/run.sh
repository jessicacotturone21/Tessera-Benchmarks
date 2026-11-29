#!/usr/bin/env bash
#
# Time the arms built by build.sh.
#
#   ./run.sh [rounds] [seconds per measurement] [mesh sizes...]
#                              defaults: 5 rounds, 1 s, meshes 20 40
#
# A mesh size n is an n x n x n hex8 unit cube, 8 quadrature points per
# element: 20 is 64,000 points (~25 MB of per-point data), 40 is 512,000
# (~200 MB). Arms are interleaved within each round so drift in machine load
# hits all alike; 1 rank, 1 thread, pinned to CPU $CPU (default 8). Each run
# prints ns per quadrature point for CalcIncrEndDefGrad and for ModelSetup,
# each the median of 5 batches; the table is the median of that over rounds.
#
# Before timing, checks every arm's checksums (see exa_defgrad_bench.cpp,
# verify): rcbase and gxx must agree with each other to 1e-12 relative, and
# annotated with rcbase to 1e-12 relative. Not bit for bit: the closed-form
# 3x3 inverse rounds differently from MFEM's Gauss-Jordan Invert().
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

ROUNDS="${1:-$RUNS}"
SECONDS_PER="${2:-1.0}"
shift $(( $# < 2 ? $# : 2 ))
SIZES=("$@")
[[ ${#SIZES[@]} -eq 0 ]] && SIZES=(20 40)
ARMS=(gxx rcbase annotated)

run() { local arm=$1; shift; OMP_NUM_THREADS=1 taskset -c "$CPU" "$HERE/build/exa_defgrad_bench_$arm" "$@" 2>/dev/null; }

mkdir -p "$HERE/results"
RAW="$HERE/results/$(date +%F_%H%M%S).txt"
tessera_header > "$RAW"
for n in "${SIZES[@]}"; do
  ./make_options.sh "$n" > /dev/null
  pushd "build/run/N$n" > /dev/null

  echo "== N=$n correctness =="
  # ExaConstit prints its own banner to stdout; keep the checksum lines.
  for arm in "${ARMS[@]}"; do
    run "$arm" options.toml verify | grep -E '^(incr_def_grad|end_def_grad|eulerian|lagrangian|log|setup incr) ' > "verify_$arm.txt"
  done
  python3 - verify_gxx.txt verify_rcbase.txt verify_annotated.txt <<'EOF'
import sys
g, b, a = ({l.split()[0] + " " + l.split()[1] if len(l.split()) > 2 else l.split()[0]: float(l.split()[-1])
            for l in open(f) if l.strip()} for f in sys.argv[1:])
bad = False
for k in b:
    for other, name in ((g, "gxx"), (a, "annotated")):
        rel = abs(other[k] - b[k]) / max(abs(b[k]), 1e-300)
        flag = "" if rel <= 1e-12 else "   <-- FAIL"
        bad |= bool(flag)
        print(f"  {k:<14} rcbase {b[k]: .17e}  {name:<9} rel diff {rel:.1e}{flag}")
sys.exit(1 if bad else 0)
EOF

  echo "== N=$n timing: $ROUNDS rounds, ${SECONDS_PER}s per measurement =="
  for ((r = 1; r <= ROUNDS; r++)); do
    tessera_wait_quiet >> "$RAW"
    for arm in "${ARMS[@]}"; do
      run "$arm" options.toml "$SECONDS_PER" | tail -1 | awk -v a="$arm" -v r="$r" -v n="$n" '{ print n, a, r, $3, $4 }' >> "$RAW"
    done
    echo "  round $r done"
  done
  popd > /dev/null
done

echo
echo "== median ns per quadrature point ($RAW) =="
python3 - "$RAW" <<'EOF'
import sys, statistics, collections
t = collections.defaultdict(list)
for line in open(sys.argv[1]):
    if line.startswith("#"):
        continue
    n, arm, _, d, s = line.split()
    t[(n, arm, "d")].append(float(d)); t[(n, arm, "s")].append(float(s))
sizes = sorted({k[0] for k in t}, key=int)
for what, label in (("d", "CalcIncrEndDefGrad"), ("s", "ModelSetup")):
    print(label)
    print(f"  {'N':>3} {'qpts':>8} {'gxx':>9} {'rcbase':>9} {'annotated':>9}  {'rcbase/annot':>12}  {'spread (min..max rcbase/annot)':>30}")
    for n in sizes:
        g, b, a = (statistics.median(t[(n, arm, what)]) for arm in ("gxx", "rcbase", "annotated"))
        ratios = [x / y for x, y in zip(t[(n, "rcbase", what)], t[(n, "annotated", what)])]
        print(f"  {n:>3} {int(n)**3 * 8:>8} {g:>9.1f} {b:>9.1f} {a:>9.1f}  {b / a:>11.3f}x  {min(ratios):>14.3f}..{max(ratios):.3f}")
EOF
