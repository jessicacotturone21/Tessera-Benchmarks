#!/usr/bin/env bash
#
# Builds five small programs over our own container library (src/tvec.h), each
# with and without its Tessera rules, plus a -DKILL control where the fact must
# not hold:
#
#   s1_sorted_lookup    sort() guarantees sorted: contains -> binary_search
#   s1b_hoisted_check   no fact: contains -> is_sorted + contains_if, and the
#                       pure is_sorted leaves the query loop (hoist)
#   s3_set_algebra      sorted(a), sorted(b): set_intersect -> intersect_sorted;
#                       conditional guarantee sorted(out): out.contains ->
#                       binary_search
#   s6_heap             make()/push() guarantee heap: max -> front
#   s7_hash_index       build_index is pure and free releases it: the
#                       build/free pair leaves the query loop (hoist)
#
#   ./build.sh  ->  build/<prog>_{rcbase,tessera,plain}
#
# Arms (all one source file, the same compile flags):
#   rcbase    -DNO_RULES, through reactant-clang and the Tessera pipeline it
#             reports (no tessera-hoist-invariant): no rule, no hoist
#   tessera   the rules on, the same pipeline with tessera-hoist-invariant
#             added after tessera-apply-pdl (build/opt-hoist.sh)
#   plain     reactant-clang with DISABLE_REACTANT=1, i.e. clang -O2 with no
#             MLIR pipeline at all: the baseline the first measurements
#             (stdlib-bench/out/times2.txt) used; kept so they can be compared
#
# Evidence that each rewrite fired where expected and nowhere else:
#   results/calls.txt  for every program and arm, the Tessera calls in main
#                      after tessera-apply-pdl (+ hoist), each with its loop
#                      depth, and the library calls left in main in the final IR
#   the check at the end fails the build if any expectation is not met.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
require "reactant-clang" "${RC[0]}"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
JOBS=${JOBS:-4}
FLAGS=(-O2 -std=c++17 -I"$HERE/src")
# program[:define] -> build name
PROGS=(s1_sorted_lookup s1_sorted_lookup:KILL s1b_hoisted_check s1b_hoisted_check:KILL
       s3_set_algebra s3_set_algebra:KILL s6_heap s7_hash_index s7_hash_index:KILL)
mkdir -p build results

# ENZYMEXLA_OPT with tessera-hoist-invariant inserted after tessera-apply-pdl,
# so tessera_replay can be reused unchanged (as in graphviz-neato-uniform-bfs).
cat > build/opt-hoist.sh <<EOF
#!/usr/bin/env bash
args=()
for a in "\$@"; do args+=("\${a/tessera-apply-pdl,/tessera-apply-pdl,tessera-hoist-invariant,}"); done
exec "$ENZYMEXLA_OPT" "\${args[@]}"
EOF
chmod +x build/opt-hoist.sh

build_one() {  # build_one <program[:define]> <arm>
  local spec=$1 arm=$2 src name def=() out
  src=src/${spec%%:*}.cpp; name=${spec%%:*}
  if [[ $spec == *:* ]]; then def=(-D"${spec#*:}"); name+=_$(tr A-Z a-z <<< "${spec#*:}"); fi
  out=build/${name}_$arm
  case $arm in
    plain)
      DISABLE_REACTANT=1 "${RC[@]}" "${FLAGS[@]}" "${def[@]}" -c "$src" -o "$out.o" > "$out.object.log" 2>&1 ||
        { tail -20 "$out.object.log" >&2; return 1; } ;;
    rcbase)
      tessera_replay "$out" "$src" "${FLAGS[@]}" "${def[@]}" -DNO_RULES -- -O2 ;;
    tessera)
      ENZYMEXLA_OPT=$HERE/build/opt-hoist.sh tessera_replay "$out" "$src" "${FLAGS[@]}" "${def[@]}" -- -O2 ;;
  esac
  g++ "$out.o" -o "$out"
  # The IR right after the rewrite (and, for tessera, the hoist), where the
  # loops are still structured, so a call's loop depth can be read off.
  if [[ $arm != plain ]]; then
    local p; p=$(cat "$out.pipeline.txt")
    p="${p%%tessera-apply-pdl*}tessera-apply-pdl"
    [[ $arm == tessera ]] && p+=",tessera-hoist-invariant"
    "$ENZYMEXLA_OPT" "$out.imported.mlir" --pass-pipeline="builtin.module($p)" -o "$out.rewritten.mlir" 2> /dev/null
  fi
  echo "  built $out"
}
pids=()
for spec in "${PROGS[@]}"; do
  for arm in rcbase tessera plain; do
    while (($(jobs -rp | wc -l) >= JOBS)); do wait -n; done
    build_one "$spec" "$arm" &
    pids+=($!)
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done

# Evidence and checks.
python3 - "$HERE/build" "$HERE/results/calls.txt" <<'EOF'
import re, subprocess, sys
build, out = sys.argv[1], sys.argv[2]

def main_lines(path):
    lines, inside = [], False
    for line in open(path):
        if re.search(r'func.*@main\(', line): inside = True
        elif inside and line.startswith('  }'): break
        elif inside: lines.append(line)
    return lines

def tessera_calls(path):
    """[(op, loop depth)] for every tessera.call in main, in order."""
    calls, stack = [], []          # stack of (indent, is_loop) for open regions
    for line in main_lines(path):
        indent = len(line) - len(line.lstrip())
        s = line.strip()
        if s.startswith('}'):
            while stack and stack[-1][0] > indent: stack.pop()
            closed = stack.pop() if stack else (indent, False)
            if s.endswith('{'): stack.append(closed)   # } else { / } do {: same op, next region
            continue
        m = re.search(r'tessera\.call @([\w.]+)', s)
        if m: calls.append((m.group(1), sum(l for _, l in stack)))
        if s.endswith('{'):
            stack.append((indent, bool(re.search(r'\b(affine\.for|scf\.for|scf\.while|scf\.parallel|affine\.parallel)\b', s))))
    return calls

def final_calls(path):
    names = re.findall(r'llvm\.call (?:tail )?@(\w+)', ''.join(main_lines(path)))
    keep = [n for n in names if re.match(r'_ZN\d+Int|_Z\d+(set_|index_)|free$', n)]
    dem = subprocess.run(['c++filt'], input='\n'.join(keep), capture_output=True, text=True).stdout.split('\n')
    counts = {}
    for d in dem:
        if d:
            d = re.sub(r'\(.*', '', d)
            counts[d] = counts.get(d, 0) + 1
    return counts

def fmt(calls): return ' '.join(f'{op}@{d}' for op, d in calls)

# Expectations, per program, for the tessera and rcbase arms:
#   ops that must appear (with a loop depth, or None for any) and ops that must not.
LOOKUP = [('vec.contains', 1)]
EXPECT = {
  's1_sorted_lookup':  {'tessera': ([('vec.binary_search', 1)], ['vec.contains', 'vec.contains_if']),
                        'rcbase': (LOOKUP, ['vec.binary_search'])},
  's1_sorted_lookup_kill': {'tessera': ([('vec.is_sorted', 0), ('vec.contains_if', 1)],
                                        ['vec.binary_search', 'vec.contains']),
                        'rcbase': (LOOKUP, ['vec.binary_search'])},
  's1b_hoisted_check': {'tessera': ([('vec.is_sorted', 0), ('vec.contains_if', 1)], ['vec.contains']),
                        'rcbase': (LOOKUP, ['vec.is_sorted', 'vec.contains_if'])},
  's1b_hoisted_check_kill': {'tessera': ([('vec.is_sorted', 1), ('vec.contains_if', 1)], ['vec.contains']),
                        'rcbase': (LOOKUP, ['vec.is_sorted', 'vec.contains_if'])},
  's3_set_algebra':    {'tessera': ([('set.intersect_sorted', 0), ('vec.binary_search', 1)],
                                    ['set.intersect', 'vec.contains', 'vec.contains_if']),
                        'rcbase': ([('set.intersect', 0)] + LOOKUP, ['set.intersect_sorted', 'vec.binary_search'])},
  's3_set_algebra_kill': {'tessera': ([('set.intersect', 0)], ['set.intersect_sorted', 'vec.binary_search']),
                        'rcbase': ([('set.intersect', 0)] + LOOKUP, ['set.intersect_sorted', 'vec.binary_search'])},
  's6_heap':           {'tessera': ([('heap.front', 0), ('heap.max', 0), ('heap.front', 1)], []),
                        'rcbase': ([('heap.max', 0), ('heap.max', 0), ('heap.max', 1)], ['heap.front'])},
  's7_hash_index':     {'tessera': ([('vec.build_index', 0), ('idx.lookup', 1), ('c.free', 0)], []),
                        'rcbase': ([('vec.build_index', 1), ('idx.lookup', 1), ('c.free', 1)], [])},
  's7_hash_index_kill': {'tessera': ([('vec.build_index', 1), ('idx.lookup', 1), ('c.free', 1)], []),
                        'rcbase': ([('vec.build_index', 1), ('idx.lookup', 1), ('c.free', 1)], [])},
}
failed = []
with open(out, 'w') as f:
    f.write('# Tessera calls in main after tessera-apply-pdl (tessera arm: + tessera-hoist-invariant),\n'
            '# as op@loop-depth (0 = outside every loop); then the library calls left in main in the\n'
            '# final IR (build/<prog>_<arm>.final.mlir), with counts.\n')
    for prog, arms in EXPECT.items():
        for arm, (must, mustnot) in arms.items():
            calls = tessera_calls(f'{build}/{prog}_{arm}.rewritten.mlir')
            fin = final_calls(f'{build}/{prog}_{arm}.final.mlir')
            rest = list(calls)
            ok = True
            for want in must:
                if want in rest: rest.remove(want)
                else: ok = False; failed.append(f'{prog}_{arm}: expected {want[0]} at loop depth {want[1]}')
            for op in mustnot:
                if any(c[0] == op for c in calls):
                    ok = False; failed.append(f'{prog}_{arm}: {op} must not appear')
            line = (f'{prog + "_" + arm:32s} {"ok  " if ok else "FAIL"} {fmt(calls)}\n'
                    f'{"":32s}      final: {", ".join(f"{k} x{v}" for k, v in fin.items())}\n')
            f.write(line); sys.stdout.write(line)
if failed:
    print('\n'.join(failed), file=sys.stderr); sys.exit(1)
print('  all rewrite checks passed; evidence in results/calls.txt')
EOF
# The remarks Tessera printed for the s1 kill control (why contains stays linear).
grep -h 'remark' build/s1_sorted_lookup_kill_tessera.final.err > results/s1_kill_remarks.txt || true
