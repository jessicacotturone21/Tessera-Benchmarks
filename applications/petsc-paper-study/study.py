#!/usr/bin/env python3
"""Paper-grade timing and correctness study of the PETSc SPD rule.

Uses the binaries that ../petsc-bench-kspsolve/build.sh and
../petsc-ksp-tutorials/build.sh produce; it builds nothing itself.

  ./study.py time   [--reps N] [--big-reps N] [--only bench,ex2,...] [--tiers 10k,40k,...]
  ./study.py check  [--only ...] [--tiers ...]     untimed correctness + roofline data
  ./study.py equal  [--reps N] [--only ...] [--tiers ...]   time to equal true-residual accuracy

Protocol (time):
  * every (program, size) is a block; inside a block, each arm runs once as a
    discarded warm-up, then N rounds follow, each round running all arms in an
    order shuffled with a fixed seed, so slow drift in machine load hits every
    arm alike and no arm always runs first;
  * one MPI rank, OMP_NUM_THREADS=1, pinned with taskset to $CPU (default 60);
  * per run we log: the program's solve time (factorization + Krylov solve),
    the whole-process wall time, iterations, convergence reason, the program's
    own accuracy line, the 1-minute load average, and how busy the other cores
    of the same L3 domain were during the run (other users share the machine).
Raw rows go to results/<mode>_<timestamp>.csv; analysis is in analyze.py.
"""
import argparse, csv, os, random, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPS = HERE.parent
CPU = int(os.environ.get("CPU", "60"))
SEED = 20261103

ARMS = ["stripped", "manual", "manual+cg", "tessera", "shipped_tessera"]

# Target unknown counts; each program gets the size parameter that comes closest.
TIERS = ["10k", "40k", "160k", "640k", "2.5M"]
PROGRAMS = {
    #           binary prefix                               size flag   size per tier                                          unknowns(size)
    "bench": dict(bin="petsc-bench-kspsolve/build/bench_", flag="n",  sizes={"10k": 22, "40k": 34, "160k": 54, "640k": 86, "2.5M": 136}, dofs=lambda s: s ** 3),
    "ex2":   dict(bin="petsc-ksp-tutorials/build/ex2_",    flag="mn", sizes={"10k": 100, "40k": 200, "160k": 400, "640k": 800},       dofs=lambda s: s * s),
    "ex54":  dict(bin="petsc-ksp-tutorials/build/ex54_",   flag="ne", sizes={"10k": 99, "40k": 199, "160k": 399, "640k": 799},        dofs=lambda s: (s + 1) ** 2),
    "ex55":  dict(bin="petsc-ksp-tutorials/build/ex55_",   flag="ne", sizes={"10k": 70, "40k": 141, "160k": 282, "640k": 565},        dofs=lambda s: 2 * (s + 1) ** 2),
    "ex56":  dict(bin="petsc-ksp-tutorials/build/ex56_",   flag="ne", sizes={"10k": 14, "40k": 23, "160k": 37, "640k": 59},           dofs=lambda s: 3 * (s + 1) ** 3),
}
BIG = {"640k", "2.5M"}


def size_args(prog, s):
    f = PROGRAMS[prog]["flag"]
    return ["-m", str(s), "-n", str(s)] if f == "mn" else [f"-{f}", str(s)]


def binary(prog, arm):
    return str(APPS / (PROGRAMS[prog]["bin"] + arm.split("+")[0]))


def arm_opts(arm):
    return ["-ksp_type", "cg"] if arm.endswith("+cg") else []


# ---- neighbour load: how busy the other CPUs sharing our L3 were -------------
def l3_siblings(cpu):
    p = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list").read_text().strip()
    out = []
    for part in p.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [c for c in out if c != cpu]


SIBS = l3_siblings(CPU)


def cpu_times():
    t = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:]))
            t[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return t


def busy(t0, t1, cpus):
    s = 0.0
    for c in cpus:
        tot = t1[c][0] - t0[c][0]
        idle = t1[c][1] - t0[c][1]
        s += 0 if tot <= 0 else 1 - idle / tot
    return s  # in "cores busy"


# ---- running and parsing ------------------------------------------------------
def parse(prog, out):
    r = {}
    if prog == "bench":
        m = re.search(r"^KSPSolve:\s+([\d.eE+-]+)", out, re.M); r["solve_s"] = float(m.group(1)) if m else None
        m = re.search(r"^KSP iters:\s+(\d+)", out, re.M); r["iters"] = int(m.group(1)) if m else None
        m = re.search(r"^Error norm:\s+([\d.eE+-]+)", out, re.M); r["accuracy"] = m.group(1) if m else ""
    else:
        ev = {}
        for name in ("KSPSetUp", "KSPSolve"):
            m = re.search(rf"^{name}\s+\d+\s+[\d.]+\s+([\d.eE+-]+)", out, re.M)
            ev[name] = float(m.group(1)) if m else 0.0
        # ex2 calls KSPSolve only (setup happens inside it); ex54/55/56 call KSPSetUp first.
        r["solve_s"] = ev["KSPSolve"] + (ev["KSPSetUp"] if prog != "ex2" else 0.0)
        m = re.search(r"iterations (\d+)", out); r["iters"] = int(m.group(1)) if m else None
        m = re.search(r"Norm of error ([\d.eE+-]+)", out); r["accuracy"] = m.group(1) if m else ""
    m = re.search(r"Linear solve (converged|did not converge) due to (\w+)", out)
    r["reason"] = m.group(2) if m else ("CONVERGED(no reason printed)" if r.get("iters") is not None else "UNKNOWN")
    m = re.search(r"KSP final norm of residual ([\d.eE+-]+)", out); r["true_res"] = m.group(1) if m else ""
    return r


def run_once(prog, arm, s, extra=(), cwd=None):
    cmd = ["taskset", "-c", str(CPU), binary(prog, arm), *size_args(prog, s), *arm_opts(arm),
           "-ksp_converged_reason", "-ksp_max_it", "100000", *(["-log_view"] if prog != "bench" else []), *extra]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    t0 = cpu_times(); w0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd)
    wall = time.perf_counter() - w0; t1 = cpu_times()
    if p.returncode != 0:
        sys.stderr.write(f"FAILED {' '.join(cmd)}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}\n")
    r = parse(prog, p.stdout)
    r.update(wall_s=round(wall, 6), rc=p.returncode, load1=open("/proc/loadavg").read().split()[0],
             l3_neighbours_busy=round(busy(t0, t1, SIBS), 3))
    return r, p.stdout, cmd


FIELDS = ["mode", "program", "tier", "size", "unknowns", "arm", "round", "order", "solve_s", "wall_s", "iters",
          "reason", "accuracy", "true_res", "rc", "load1", "l3_neighbours_busy", "timestamp"]


def selected(args):
    progs = args.only.split(",") if args.only else list(PROGRAMS)
    tiers = args.tiers.split(",") if args.tiers else TIERS
    return [(p, t) for p in progs for t in tiers if t in PROGRAMS[p]["sizes"]]


def timed(args, mode, extra_for_arm):
    rng = random.Random(SEED)
    (HERE / "results").mkdir(exist_ok=True)
    path = HERE / "results" / f"{mode}_{time.strftime('%Y-%m-%d_%H%M%S')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        f.write(f"# cpu={CPU} l3_siblings={SIBS} seed={SEED} reps={args.reps} big_reps={args.big_reps}\n")
        for prog, tier in selected(args):
            s = PROGRAMS[prog]["sizes"][tier]
            arms = args.arms.split(",") if args.arms else ARMS
            warm, timed_arms = [], []
            for arm in arms:  # warm-up: page cache, binary loading, CPU frequency ramp
                r = run_once(prog, arm, s, extra_for_arm(arm))[0]
                if r["reason"].startswith("DIVERGED") or r["rc"] != 0:
                    # A solve that hits the iteration cap has no meaningful time (it is set by the cap):
                    # keep this one row (round 0) as the record and do not time the arm further.
                    w.writerow(dict(mode=mode, program=prog, tier=tier, size=s, unknowns=PROGRAMS[prog]["dofs"](s), arm=arm,
                                    round=0, order=-1, timestamp=time.strftime("%H:%M:%S"), **{k2: r.get(k2) for k2 in FIELDS if k2 in r}))
                    f.flush(); print(f"{prog} {tier} {arm}: did not converge ({r['reason']}, {r['iters']} it, {r['solve_s']} s); not timed", flush=True)
                else:
                    timed_arms.append(arm); warm.append(r["wall_s"])
            # Fewer rounds where one run is long: such runs vary by about 1%, and 10 rounds would take hours.
            reps = args.big_reps if (tier in BIG or max(warm) > 60) else args.reps
            for rnd in range(1, reps + 1):
                order = timed_arms[:]; rng.shuffle(order)
                for k, arm in enumerate(order):
                    r, _, _ = run_once(prog, arm, s, extra_for_arm(arm))
                    row = dict(mode=mode, program=prog, tier=tier, size=s, unknowns=PROGRAMS[prog]["dofs"](s), arm=arm,
                               round=rnd, order=k, timestamp=time.strftime("%H:%M:%S"),
                               **{k2: r.get(k2) for k2 in FIELDS if k2 in r})
                    w.writerow(row); f.flush()
                    print(f"{prog:5} {tier:5} {arm:10} r{rnd} {r['solve_s']!s:>10} s  it={r['iters']} {r['reason']} "
                          f"nb={r['l3_neighbours_busy']}", flush=True)
    print("wrote", path)


def check(args):
    """One untimed run per arm with diagnostics: solver view, true residual, residual history,
    solution and right-hand side dumped in PETSc binary, and -log_view for flop counts."""
    out_root = HERE / "results" / f"check_{time.strftime('%Y-%m-%d_%H%M%S')}"
    for prog, tier in selected(args):
        s = PROGRAMS[prog]["sizes"][tier]
        d = out_root / f"{prog}_{tier}"; d.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            tag = arm.replace("+", "_")
            extra = ["-ksp_view", "-ksp_view_final_residual", f"-ksp_monitor", f"ascii:{d}/monitor_{tag}.txt",
                     "-ksp_view_solution", f"binary:{d}/x_{tag}.bin", "-ksp_view_rhs", f"binary:{d}/b_{tag}.bin"]
            if prog == "bench":
                extra += ["-log_view"]
            r, out, cmd = run_once(prog, arm, s, extra, cwd=d)
            (d / f"stdout_{tag}.txt").write_text("# " + " ".join(cmd) + "\n" + out)
            print(f"{prog:5} {tier:5} {arm:10} it={r['iters']} {r['reason']} true_res={r['true_res']} acc={r['accuracy']}", flush=True)
    print("wrote", out_root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "check", "equal"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--big-reps", type=int, default=5)
    ap.add_argument("--only"); ap.add_argument("--tiers"); ap.add_argument("--arms")
    ap.add_argument("--rtol", default="1e-6")
    args = ap.parse_args()
    if args.mode == "time":
        timed(args, "time", lambda arm: [])
    elif args.mode == "check":
        check(args)
    else:
        # Equal accuracy: every arm stops when the TRUE (unpreconditioned) residual has dropped by rtol.
        # GMRES can only monitor the true residual with right preconditioning; CG can with either.
        def extra(arm):
            e = ["-ksp_norm_type", "unpreconditioned", "-ksp_rtol", args.rtol]
            return e + (["-ksp_pc_side", "right"] if arm in ("stripped", "manual") else [])
        args.arms = args.arms or "stripped,manual,tessera"
        timed(args, "equal", extra)


if __name__ == "__main__":
    main()
