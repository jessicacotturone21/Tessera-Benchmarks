#!/usr/bin/env python3
"""Summarises the study's raw results into the tables the report uses (standard library only).

  ./analyze.py

Two timing passes, each its own comparison measured in the same shuffled rounds:
  * headline: manual (PETSc's file as shipped) vs shipped_tessera (that file + one tessera_guarantees line),
    from the newest results/{time,equal}_*.csv that contain shipped_tessera rows;
  * side note: stripped (shipped file minus its hand-written MatSetOption lines) vs tessera (stripped + the line),
    from the first pass (FIRST_TIME, FIRST_EQUAL below).
The correctness/roofline data come from the newest results/check_* directory.

Writes results/summary/*.csv and prints markdown tables.
"""
import csv, glob, math, random, re, statistics as st, struct, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "summary"
ORDER = ["bench", "ex2", "ex54", "ex55", "ex56"]
TIERS = ["10k", "40k", "160k", "640k", "2.5M"]
ARMS = ["stripped", "manual", "manual+cg", "tessera", "shipped_tessera"]
PAIRS = [("manual", "shipped_tessera"), ("stripped", "tessera")]   # (baseline, with the annotation)
FIRST_TIME, FIRST_EQUAL = "time_2026-11-03_merged.csv", "equal_2026-11-03_041018.csv"


def newest(pat):
    c = sorted(glob.glob(str(RES / pat)))
    return Path(c[-1]) if c else None


def load_rows(path):
    with open(path) as f:
        return [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]


def median(x): return st.median(x)


def boot_ratio_ci(a, b, n=10000, seed=1):
    """95% percentile bootstrap CI of median(a)/median(b), resampling a and b independently."""
    rng = random.Random(seed); v = []
    for _ in range(n):
        v.append(median(rng.choices(a, k=len(a))) / median(rng.choices(b, k=len(b))))
    v.sort()
    return v[int(0.025 * n)], v[int(0.975 * n) - 1]


# ---------------------------------------------------------------- timing ----
def timing_tables(path, tag):
    rows = load_rows(path)
    g = defaultdict(list); meta = {}
    capped = {}  # arms that hit the iteration cap in their warm-up and were not timed
    for r in rows:
        k = (r["program"], r["tier"], r["arm"])
        meta[(r["program"], r["tier"])] = (int(r["size"]), int(r["unknowns"]))
        if r["round"] == "0":
            capped[k] = r; continue
        g[k].append(r)
    summ, sp = [], []
    for (p, t), (size, dofs) in sorted(meta.items(), key=lambda kv: (ORDER.index(kv[0][0]), TIERS.index(kv[0][1]))):
        arms = [a for a in ARMS if (p, t, a) in g]
        T = {a: [float(r["solve_s"]) for r in g[(p, t, a)]] for a in arms}
        W = {a: [float(r["wall_s"]) for r in g[(p, t, a)]] for a in arms}
        it = {a: sorted({r["iters"] for r in g[(p, t, a)]}) for a in arms}
        rs = {a: sorted({r["reason"] for r in g[(p, t, a)]}) for a in arms}
        nb = {a: max(float(r["l3_neighbours_busy"]) for r in g[(p, t, a)]) for a in arms}
        for a in arms:
            x = sorted(T[a]); q = st.quantiles(x, n=4) if len(x) > 1 else [x[0]] * 3
            summ.append(dict(program=p, tier=t, size=size, unknowns=dofs, arm=a, runs=len(x), median_s=f"{median(x):.6g}",
                             min_s=f"{x[0]:.6g}", max_s=f"{x[-1]:.6g}", iqr_s=f"{q[2]-q[0]:.3g}",
                             cv_pct=f"{100*st.pstdev(x)/st.mean(x):.2f}" if len(x) > 1 else "",
                             median_wall_s=f"{median(W[a]):.6g}", iterations="/".join(it[a]), reasons="/".join(rs[a]),
                             max_l3_neighbours_busy=nb[a]))
        for a in ARMS:
            if (p, t, a) in capped:
                c = capped[(p, t, a)]
                summ.append(dict(program=p, tier=t, size=size, unknowns=dofs, arm=a, runs=0, median_s=f">{float(c['solve_s']):.6g}",
                                 iterations=f">{c['iters']}", reasons=c["reason"]))
        for base, treat in PAIRS:
            if treat not in T: continue
            row = dict(program=p, tier=t, size=size, unknowns=dofs, baseline=base, treated=treat)
            if base not in T and (p, t, base) in capped:
                c = capped[(p, t, base)]
                row.update(speedup=f">{float(c['solve_s'])/median(T[treat]):.1f}", ci="baseline did not converge",
                           iters_baseline=f">{c['iters']} ({c['reason']})", iters_treated="/".join(it[treat]))
                sp.append(row); continue
            if base not in T: continue
            s_ = median(T[base]) / median(T[treat]); lo, hi = boot_ratio_ci(T[base], T[treat])
            i_b, i_t = float(it[base][0]), float(it[treat][0])
            row.update(speedup=f"{s_:.3f}", ci=f"[{lo:.3f}, {hi:.3f}]", wall_speedup=f"{median(W[base])/median(W[treat]):.3f}",
                       iters_baseline="/".join(it[base]), iters_treated="/".join(it[treat]),
                       iteration_ratio=f"{i_b/i_t:.3f}",
                       per_iteration_cost_ratio=f"{(median(T[base])/i_b)/(median(T[treat])/i_t):.3f}")
            for ref in ("manual", "manual+cg"):   # extra reference points measured in the same rounds
                if ref in T and ref != base:
                    row[f"vs_{ref}"] = f"{median(T[ref])/median(T[treat]):.3f}"
            sp.append(row)
    write(f"{tag}_summary.csv", summ); write(f"{tag}_speedups.csv", sp)
    return summ, sp


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    if not rows: return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ----------------------------------------------------------- correctness ----
def read_vec(path):
    b = Path(path).read_bytes()
    cid, n = struct.unpack(">ii", b[:8])
    assert cid == 1211214, path
    return struct.unpack(f">{n}d", b[8:8 + 8 * n])


def norm(v): return math.sqrt(sum(x * x for x in v))


def diffnorm(a, b): return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


EVENT = re.compile(r"^(\w+)\s+(\d+)\s+[\d.]+\s+([\d.eE+-]+)\s+[\d.]+\s+([\d.eE+-]+)\s")


def events(text):
    ev = defaultdict(lambda: [0, 0.0, 0.0])
    on = False
    for line in text.splitlines():
        if line.startswith("--- Event Stage"): on = True; continue
        if on:
            m = EVENT.match(line)
            if m:
                e = ev[m.group(1)]; e[0] += int(m.group(2)); e[1] += float(m.group(3)); e[2] += float(m.group(4))
    return ev


def bytes_model(ev, n, nnzA, nnzF, icc):
    """Lower-bound memory traffic (bytes) of the solve: each kernel streams its operands once,
    8-byte values, 4-byte column indices, no reuse between kernels, no write-allocate."""
    B = 0.0
    c = lambda k: ev[k][0] if k in ev else 0
    F = lambda k: ev[k][2] if k in ev else 0.0
    B += c("MatMult") * (12 * nnzA + 4 * (n + 1) + 16 * n)
    # ILU: AIJ factor read once per solve; ICC: upper-triangular SBAIJ factor read twice (U^T then U).
    fac = (2 * (12 * nnzF + 4 * (n + 1)) if icc else 12 * nnzF + 4 * 2 * (n + 1))
    B += c("MatSolve") * (fac + 16 * n)
    B += (c("MatLUFactorNum") + c("MatCholFctrNum")) * (12 * nnzA + 2 * 12 * nnzF)
    B += 4 * F("VecMDot") + 8 * n * c("VecMDot")          # k+1 vectors read, 2nk flops
    B += 4 * F("VecMAXPY") + 16 * n * c("VecMAXPY")       # k vectors read, y read+written
    B += 16 * n * (c("VecDot") + c("VecTDot")) + 8 * n * c("VecNorm")
    B += 24 * n * (c("VecAXPY") + c("VecAYPX") + c("VecWAXPY")) + 32 * n * c("VecAXPBYCZ")
    B += 16 * n * (c("VecScale") + c("VecCopy")) + 8 * n * c("VecSet")
    return B


LEAF_FLOPS = ["MatMult", "MatSolve", "MatLUFactorNum", "MatCholFctrNum", "VecMDot", "VecMAXPY", "VecDot", "VecTDot", "VecNorm",
              "VecAXPY", "VecAYPX", "VecWAXPY", "VecAXPBYCZ", "VecScale"]


def check_tables(root, med_time):
    cor, roof, brk = [], [], []
    for d in sorted(root.iterdir(), key=lambda d: (ORDER.index(d.name.split("_")[0]), TIERS.index(d.name.split("_")[1]))):
        p, t = d.name.split("_")
        X, info = {}, {}
        arms = [a for a in ARMS if (d / f"stdout_{a.replace('+', '_')}.txt").exists()]
        for a in arms:
            tag = a.replace("+", "_")
            out = (d / f"stdout_{tag}.txt").read_text()
            types = re.findall(r"^  type: (\w+)", out, re.M)[:2]
            m = re.search(r"rows=(\d+), cols=\d+(?:, bs=\d+)?\n\s+total: nonzeros=(\d+)", out.split("Factored matrix")[-1])
            n, nnzA = int(m.group(1)), int(m.group(2))
            mf = re.search(r"Factored matrix:.*?total: nonzeros=(\d+)", out, re.S)
            nnzF = int(mf.group(1)) if mf else nnzA
            it = re.search(r"(?:iterations|KSP iters:)\s+(\d+)", out)
            reason = re.search(r"Linear solve (?:converged|did not converge) due to (\w+)", out)
            res = float(re.search(r"KSP final norm of residual ([\d.eE+-]+)", out).group(1))
            acc = re.search(r"(?:Norm of error|Error norm:)\s+([\d.eE+-]+)", out)
            x = read_vec(d / f"x_{tag}.bin"); b = read_vec(d / f"b_{tag}.bin"); X[a] = x
            normtype = re.search(r"using (\w+) norm type", out)
            info[a] = dict(program=p, tier=t, arm=a, ksp=types[0] if types else "", pc=types[1] if len(types) > 1 else "",
                           norm_type=normtype.group(1) if normtype else "", unknowns=n, nnz=nnzA, factor_nnz=nnzF,
                           iterations=int(it.group(1)), reason=reason.group(1) if reason else "",
                           true_rel_residual=f"{res / norm(b):.3e}", error_norm=acc.group(1) if acc else "",
                           history_identical_to_manual_cg="", solution_identical_to_manual_cg="")
            ev = events(out)
            F = sum(ev[k][2] for k in LEAF_FLOPS if k in ev)
            B = bytes_model(ev, n, nnzA, nnzF, info[a]["pc"] == "icc")
            T = med_time.get((p, t, a))
            roof.append(dict(program=p, tier=t, arm=a, unknowns=n, iterations=info[a]["iterations"], flops=f"{F:.4g}",
                             bytes_model=f"{B:.4g}", intensity_flop_per_byte=f"{F/B:.4f}",
                             median_time_s=f"{T:.6g}" if T else "", gflops=f"{F/T/1e9:.3f}" if T else "",
                             gbytes_per_s=f"{B/T/1e9:.2f}" if T else "", working_set_MB=f"{(12*nnzA+12*nnzF+8*n*(35 if info[a]['ksp'] == 'gmres' else 6))/1e6:.1f}"))
            tot = ev["KSPSolve"][1] + (ev["KSPSetUp"][1] if p != "ex2" else 0)
            part = lambda *ks: sum(ev[k][1] for k in ks if k in ev)
            brk.append(dict(program=p, tier=t, arm=a, iterations=info[a]["iterations"], solve_s_with_monitors=f"{tot:.4g}",
                            spmv=f"{part('MatMult'):.4g}", precond_apply=f"{part('MatSolve'):.4g}",
                            precond_setup=f"{part('MatLUFactorNum','MatCholFctrNum','MatILUFactorSym','MatICCFactorSym','MatGetOrdering'):.4g}",
                            gmres_orthogonalization=f"{part('KSPGMRESOrthog'):.4g}",
                            other_vector_ops=f"{part('VecTDot','VecDot','VecAXPY','VecAYPX','VecWAXPY','VecCopy','VecSet') + (part('VecNorm','VecScale') if 'KSPGMRESOrthog' not in ev else part('VecNormalize')):.4g}"))
        for a in ("tessera", "shipped_tessera"):
            if a not in arms: continue
            info[a]["history_identical_to_manual_cg"] = (d / f"monitor_{a}.txt").read_bytes() == (d / "monitor_manual_cg.txt").read_bytes()
            info[a]["solution_identical_to_manual_cg"] = (d / f"x_{a}.bin").read_bytes() == (d / "x_manual_cg.bin").read_bytes()
        ref = X["stripped"]
        for a in arms:
            info[a]["rel_diff_to_stripped_solution"] = f"{diffnorm(X[a], ref)/norm(ref):.3e}"
            cor.append(info[a])
    write("correctness.csv", cor); write("roofline.csv", roof); write("time_breakdown_check_runs.csv", brk)
    return cor, roof, brk


def md(rows, cols):
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows: s += "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n"
    return s


def has_arm(path, arm):
    return any(r["arm"] == arm for r in load_rows(path))


def main():
    second = lambda pat: next((Path(f) for f in sorted(glob.glob(str(RES / pat)), reverse=True) if has_arm(f, "shipped_tessera")), None)
    passes = [("time_stripped", RES / FIRST_TIME), ("equal_stripped", RES / FIRST_EQUAL),
              ("time_shipped", second("time_*.csv")), ("equal_shipped", second("equal_*.csv"))]
    med = {}
    for tag, path in passes:          # shipped pass last, so its manual median is the one the roofline uses
        if not path or not path.exists(): print(f"## {tag}: no data yet\n"); continue
        summ, sp = timing_tables(path, tag)
        if tag.startswith("time"):
            for r in summ:
                if not r["median_s"].startswith(">"): med[(r["program"], r["tier"], r["arm"])] = float(r["median_s"])
        print(f"## {tag} ({path.name})\n"); print(md(sp, list(sp[0].keys())) if sp else "(none)\n")
    cpath = newest("check_*")
    if cpath:
        cor, roof, brk = check_tables(cpath, med)
        print(f"## correctness ({cpath.name})\n"); print(md(cor, list(cor[0].keys())))
        print("## roofline\n"); print(md(roof, list(roof[0].keys())))
        print("## breakdown\n"); print(md(brk, list(brk[0].keys())))


if __name__ == "__main__":
    main()
