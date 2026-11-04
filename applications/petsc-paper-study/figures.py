#!/usr/bin/env python3
"""Paper figures from results/summary/*.csv (written by analyze.py). Needs numpy + matplotlib.

  python3 figures.py            -> results/figures/{speedup,speedup_stripped,breakdown,roofline}.{pdf,png}

Headline figures compare PETSc's files as shipped (baseline) with the same files plus one annotation;
speedup_stripped is the side note (hand-written SPD lines removed, then the annotation added).

Ceilings for the roofline are the single-core measurements in README.md (bandwidth probe + perf clock).
"""
import csv, math
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = HERE / "results" / "summary"; OUT = HERE / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["bench", "ex2", "ex54", "ex55", "ex56"]
NAME = {"bench": "bench_kspsolve (3D Laplacian)", "ex2": "ex2 (2D Laplacian, FD)", "ex54": "ex54 (2D Laplacian, FEM)",
        "ex55": "ex55 (2D elasticity)", "ex56": "ex56 (3D elasticity)"}
SHORT = {"bench": "bench_kspsolve", "ex2": "ex2", "ex54": "ex54", "ex55": "ex55", "ex56": "ex56"}
# Reference categorical palette, fixed order, one colour per program in every figure.
COL = {"bench": "#2a78d6", "ex2": "#eb6834", "ex54": "#1baf7a", "ex55": "#6250d6", "ex56": "#52514e"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CEIL = dict(peak_gflops=80.6, l2=150.0, l3=100.0, dram=35.0)   # GFLOP/s, GB/s

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def rows(name):
    with open(S / name) as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def speedup(src="time_shipped_speedups.csv", stem="speedup", ylabel="speedup over PETSc's file as shipped (GMRES + ICC)",
            title="Solve speedup from adding one SPD annotation to PETSc's files, by problem size"):
    sp = rows(src)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.text(9e3, 1.04, "no change (1×)", color=INK2, fontsize=7.5, va="bottom")
    for p in ORDER:
        r = [x for x in sp if x["program"] == p and not x["speedup"].startswith(">")]
        if not r: continue
        xs = [int(x["unknowns"]) for x in r]; ys = [float(x["speedup"]) for x in r]
        ci = [tuple(map(float, x["ci"].strip("[]").split(","))) for x in r]
        ax.plot(xs, ys, color=COL[p], lw=2, marker="o", ms=4.5, zorder=3)
        ax.vlines(xs, [c[0] for c in ci], [c[1] for c in ci], color=COL[p], lw=1.2, zorder=2)
        dy = {"ex2": 7, "ex55": -2, "ex54": -6}.get(p, 0)  # ex2 and ex55 end within 6% of each other at 640k
        ax.annotate(SHORT[p], (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points", color=INK, fontsize=8, va="center")
    cap = [x for x in sp if x["speedup"].startswith(">")]
    for x in cap:  # baseline hit the iteration cap: a lower bound only, drawn as an open marker with a caret
        ax.plot([int(x["unknowns"])], [24], marker="^", mfc="white", mec=COL[x["program"]], ms=6, mew=1.3)
        ax.annotate(f"{SHORT[x['program']]} 160k: baseline did not converge\n(> {float(x['speedup'][1:]):.0f}\u00d7)",
                    (int(x["unknowns"]), 24), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log", base=2)
    ax.set_yticks([0.5, 1, 2, 4, 8, 16]); ax.set_yticklabels(["0.5×", "1×", "2×", "4×", "8×", "16×"])
    ax.set_xlabel("unknowns"); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(7e3, 6e6)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    save(fig, stem)


def breakdown(tier="640k", base_arm="manual", treat_arm="shipped_tessera"):
    b = rows("time_breakdown_check_runs.csv")
    parts = [("spmv", "matrix–vector product", "#52514e"), ("precond_apply", "preconditioner apply", "#8a8984"),
             ("precond_setup", "preconditioner setup", "#bdbcb6"), ("gmres_orthogonalization", "GMRES orthogonalization", "#e34948"),
             ("other_vector_ops", "other vector work", "#dcdbd5")]
    progs = [p for p in ORDER if any(x["program"] == p and x["tier"] == tier for x in b)]
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * 2 * len(progs) + 0.9))
    y = 0; yt, yl = [], []
    for p in reversed(progs):
        base = next(x for x in b if x["program"] == p and x["tier"] == tier and x["arm"] == base_arm)
        tot = sum(float(base[k]) for k, _, _ in parts)
        for arm, lab in ((treat_arm, "+ annotation"), (base_arm, "as shipped")):
            r = next(x for x in b if x["program"] == p and x["tier"] == tier and x["arm"] == arm)
            left = 0
            for k, _, c in parts:
                w = float(r[k]) / tot
                ax.barh(y, w, left=left, color=c, height=0.72, edgecolor="white", lw=0.8)
                left += w
            ax.text(left + 0.01, y, f"{left:.2f}  ({r['iterations']} it.)", va="center", fontsize=7.5, color=INK2)
            yt.append(y); yl.append(f"{SHORT[p]}  {lab}"); y += 1
        y += 0.6
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8)
    ax.set_xlabel("solve time, as a fraction of the baseline's"); ax.set_xlim(0, 1.25)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    ax.legend(handles, [l for _, l, _ in parts], ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1))
    ax.set_title(f"Where the solve time goes (about {tier} unknowns)", loc="left", fontsize=10, color=INK)
    save(fig, "breakdown")


def roofline(tiers=("40k", "640k"), base_arm="manual", treat_arm="shipped_tessera"):
    rf = rows("roofline.csv")
    fig, axs = plt.subplots(1, len(tiers), figsize=(7.2, 3.4), sharey=True)
    for ax, tier in zip(axs, tiers):
        x = [10 ** (i / 20) for i in range(-30, 21)]
        for bw, lab in ((CEIL["l2"], "L2"), (CEIL["l3"], "L3"), (CEIL["dram"], "DRAM")):
            ys = [min(CEIL["peak_gflops"], bw * xi) for xi in x]
            ax.plot(x, ys, color=INK2, lw=0.9, ls="-" if lab == "DRAM" else (0, (3, 2)))
            ax.text(0.035, bw * 0.035 * 1.12, f"{lab} {bw:.0f} GB/s", fontsize=7, color=INK2, rotation=0)
        ax.text(3, CEIL["peak_gflops"] * 1.1, f"peak {CEIL['peak_gflops']:.0f} GFLOP/s", fontsize=7, color=INK2, ha="center")
        for p in ORDER:
            pts = {r["arm"]: r for r in rf if r["program"] == p and r["tier"] == tier and r["gflops"]}
            if base_arm not in pts or treat_arm not in pts: continue  # e.g. a baseline that did not converge
            a, b = pts[base_arm], pts[treat_arm]
            xa, ya = float(a["intensity_flop_per_byte"]), float(a["gflops"]); xb, yb = float(b["intensity_flop_per_byte"]), float(b["gflops"])
            ax.annotate("", (xb, yb), (xa, ya), arrowprops=dict(arrowstyle="-|>", color=COL[p], lw=1))
            ax.plot([xa], [ya], marker="o", mfc="white", mec=COL[p], ms=6, mew=1.4, ls="none")
            ax.plot([xb], [yb], marker="o", color=COL[p], ms=6, ls="none")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.03, 10); ax.set_ylim(0.3, 150)
        ax.set_xlabel("arithmetic intensity (flop per byte, modelled)")
        ax.set_title(f"about {tier} unknowns", loc="left", fontsize=9, color=INK)
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    axs[0].set_ylabel("achieved GFLOP/s (one core)")
    handles = [plt.Line2D([], [], color=COL[p], marker="o", ls="none") for p in ORDER] + \
              [plt.Line2D([], [], marker="o", mfc="white", mec=INK2, ls="none"), plt.Line2D([], [], marker="o", color=INK2, ls="none")]
    fig.legend(handles, [SHORT[p] for p in ORDER] + ["as shipped (hollow)", "+ annotation (filled)"], ncol=4, fontsize=7.5,
               frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22))
    fig.suptitle("Roofline: both versions are memory-bound; the annotated one moves less data", x=0.02, ha="left", fontsize=10, color=INK)
    save(fig, "roofline")


if __name__ == "__main__":
    speedup()
    speedup("time_stripped_speedups.csv", "speedup_stripped", "speedup over the file without its SPD lines (GMRES + ILU)",
            "Side note: hand-written SPD lines removed, then one annotation added")
    breakdown(); roofline()
    print("wrote", OUT)
