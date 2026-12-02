#!/usr/bin/env bash
#
# Checks that every GPU rule in tessera_gpu.h rewrites its call. Compiles
# test_rewrites.c through the Tessera pipeline (no linking, no GPU needed) and,
# for each rule "if ..., ns.op(...) -> gpu_ns.gpu_op(...)", looks at the
# function in test_rewrites.c named after the op (blas.dsyrk -> dsyrk) in the
# final MLIR. That function must:
#
#   - call the GPU wrapper once, behind tessera_has_gpu() and is_profitable(),
#     and keep the CPU call as the fallback;
#   - pass the GPU wrapper the CPU call's arguments, with each argument the
#     wrapper's annotation marks :dev=... copied to the device first;
#   - copy back exactly the :dev=out and :dev=inout arguments;
#   - return the GPU wrapper's result, if the CPU routine has one.
#
# It fails if a rule has no function in test_rewrites.c, or a function has no
# rule. To test a new rule, add a function named after its op that makes one
# call to the CPU routine.
#
#   ./test_rewrites.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../env.sh"
cd "$HERE"

require "scipy-openblas32" "$SCIPY_OPENBLAS_DIR/include/cblas.h" \
  "run setup_scipy_openblas.sh at the top of the repository, or set SCIPY_OPENBLAS_DIR"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"

mkdir -p build_check
OUT=build_check/test_rewrites
tessera_replay $OUT test_rewrites.c -O2 -std=gnu11 -I. \
  -I"$SCIPY_OPENBLAS_DIR/include" -- -O2

python3 -I - tessera_gpu.h test_rewrites.c $OUT.final.mlir <<'EOF'
import re, sys

header, source, final = (open(p).read() for p in sys.argv[1:])

# Ops: "ns.op" -> (C function, [dev mode or None per parameter]), from every
# tessera_op("...") annotation in the header. The string may be split into
# several literals; the declaration it annotates ends at the next ';', and its
# name is the identifier before the last parameter list.
ops = {}
for m in re.finditer(r'\btessera_op\(((?:\s*"[^"]*")+)\s*\)', header):
    sig = "".join(re.findall(r'"([^"]*)"', m.group(1)))
    name, params = re.fullmatch(r'\s*([\w.]+)\((.*)\)\s*', sig).groups()
    decl = header[m.end():header.index(";", m.end())]
    fn = re.search(r'(\w+)\s*\([^()]*\)\s*$', decl).group(1)
    modes = [(p.split(":dev=") + [None])[1] for p in params.split(",")]
    ops[name] = (fn, [mode and mode.strip() for mode in modes])

rules = []
for m in re.finditer(r'#pragma\s+optimize\s*(?:\\\s*\n)?\s*"([^"]*)"', header):
    # The op before "->" is the last call before it: the condition comes first.
    lhs, rhs = re.search(r'([\w.]+)\([^()]*\)\s*->\s*([\w.]+)\(', m.group(1)).groups()
    rules.append((lhs, rhs))

# Function bodies in the final MLIR, by name.
bodies = {}
for m in re.finditer(r'^  llvm\.func [^@\n]*@(\w+)\([^\n]*\{\n(.*?)^  \}', final,
                     re.M | re.S):
    bodies[m.group(1)] = m.group(2)

def calls(body, fn):
    """(result or None, [arguments]) of each call to fn in body."""
    pattern = r'^\s*(?:(%\w+) = )?llvm\.call (?:tail )?@' + fn + r'\(([^)]*)\)'
    return [(r, [a.strip() for a in args.split(",") if a.strip()])
            for r, args in re.findall(pattern, body, re.M)]

failures = 0
tested = set()
for lhs, rhs in rules:
    test = lhs.split(".")[1]
    tested.add(test)
    problems = []
    if lhs not in ops or rhs not in ops:
        problems.append(f"no tessera_op annotation for {lhs if lhs not in ops else rhs}")
    elif test not in bodies:
        problems.append(f"no function {test} in test_rewrites.c")
    else:
        body = bodies[test]
        (cpu, _), (gpu, modes) = ops[lhs], ops[rhs]
        cpu_calls, gpu_calls = calls(body, cpu), calls(body, gpu)
        for fn in ("tessera_has_gpu", "is_profitable"):
            if not calls(body, fn):
                problems.append(f"no guard call to {fn}")
        if len(cpu_calls) != 1:
            problems.append(f"{len(cpu_calls)} calls to {cpu}, expected 1 (the fallback)")
        if len(gpu_calls) != 1:
            problems.append(f"{len(gpu_calls)} calls to {gpu}, expected 1")
        if len(cpu_calls) == 1 and len(gpu_calls) == 1:
            (cpu_result, cpu_args), (gpu_result, gpu_args) = cpu_calls[0], gpu_calls[0]
            to_device = {r: args[0] for r, args in calls(body, "tessera_to_device")}
            copied_back = {args[0] for _, args in calls(body, "tessera_from_device")}
            if len(gpu_args) != len(cpu_args) or len(modes) != len(cpu_args):
                problems.append(f"{gpu} gets {len(gpu_args)} arguments, {cpu} "
                                f"{len(cpu_args)}, the annotation names {len(modes)}")
            else:
                for i, (c, g, mode) in enumerate(zip(cpu_args, gpu_args, modes)):
                    if mode is None and g != c:
                        problems.append(f"argument {i}: {g}, the CPU call passes {c}")
                    elif mode is not None and to_device.get(g) != c:
                        problems.append(f"argument {i} ({mode}): {g} is not a device copy of {c}")
                    elif mode in ("out", "inout") and c not in copied_back:
                        problems.append(f"argument {i} ({mode}): {c} is not copied back")
                    elif mode == "in" and c in copied_back:
                        problems.append(f"argument {i} (in): {c} is copied back")
            if cpu_result and not gpu_result:
                problems.append(f"{gpu}'s result is dropped")
            elif gpu_result and not re.search(re.escape(gpu_result) + r'\b(?! =)',
                                              body.split(gpu_result + " =", 1)[1]):
                problems.append(f"{gpu}'s result {gpu_result} is never used")
    print(f"  {test:8} {lhs:15} -> {rhs:17} {'ok' if not problems else 'FAIL'}")
    for p in problems:
        print(f"      {p}")
    failures += bool(problems)

for test in re.findall(r'^\w[\w\s\*]*?\b(\w+)\([^;{]*\)\s*\{', source, re.M):
    if test not in tested:
        print(f"  {test:8} FAIL: no rule in tessera_gpu.h rewrites this function's op")
        failures += 1

print(f"{len(rules)} rules, {failures} failed" if failures else
      f"all {len(rules)} rules rewrite their calls")
sys.exit(failures != 0)
EOF
