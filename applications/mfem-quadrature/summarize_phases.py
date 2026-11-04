"""Summarize a run_quad_bench.sh results file.

    python3 -I summarize.py results_<date>.txt out/dumps

Per config: medians over rounds of each phase per arm, the rcbase/annotated
speedup of each phase and of the total, CG iterations, and the largest
pointwise difference between the rcbase and annotated solutions (relative to
the largest entry), from the vectors written in round 1.
"""
import re
import statistics
import sys
from collections import defaultdict

PHASES = ["assemble_form", "assemble_rhs", "form_system", "solve"]


def parse(path):
    runs = defaultdict(list)   # (config, arm) -> [dict]
    points = {}
    for line in open(path):
        m = re.match(r"round (\d+) config (\S+) arm (\S+) (.*)", line)
        if not m:
            continue
        config, arm, rest = m.group(2), m.group(3), m.group(4)
        t = re.search(r"TIME (.*?) iterations (\d+)", rest)
        if not t:
            continue
        vals = dict(zip(t.group(1).split()[::2], map(float, t.group(1).split()[1::2])))
        vals["iterations"] = int(t.group(2))
        runs[(config, arm)].append(vals)
        pts = re.search(r"diffusion (\d+), mass (\d+), source (\d+)", rest)
        if pts:
            points[(config, arm)] = pts.groups()
    return runs, points


def max_rel_diff(a_path, b_path):
    try:
        a = [float(x) for x in open(a_path)]
        b = [float(x) for x in open(b_path)]
    except OSError:
        return None
    scale = max(abs(x) for x in a)
    return max(abs(x - y) for x, y in zip(a, b)) / scale


def main():
    runs, points = parse(sys.argv[1])
    dumps = sys.argv[2]
    configs = sorted({c for c, _ in runs}, key=lambda c: (c.split("_")[0], c))
    print("\n# medians (s); speedup = rcbase / annotated")
    for c in configs:
        med = {}
        for arm in ("gxx", "rcbase", "annotated"):
            rs = runs.get((c, arm))
            if not rs:
                continue
            med[arm] = {k: statistics.median(r[k] for r in rs) for k in PHASES}
            med[arm]["total"] = sum(med[arm][k] for k in PHASES)
            med[arm]["iterations"] = rs[0]["iterations"]
        if "rcbase" not in med or "annotated" not in med:
            continue
        r, a = med["rcbase"], med["annotated"]
        pr, pa = points.get((c, "rcbase")), points.get((c, "annotated"))
        diff = max_rel_diff(f"{dumps}/{c}_rcbase.txt", f"{dumps}/{c}_annotated.txt")
        print(f"\n{c}: points (diffusion, mass, source) {pr} -> {pa}; "
              f"CG iterations {r['iterations']} -> {a['iterations']}; "
              f"max pointwise difference {diff:.2e}" if diff is not None else "")
        for k in PHASES + ["total"]:
            g = med.get("gxx", {}).get(k)
            gs = f"  gxx {g:9.4f}" if g is not None else ""
            print(f"  {k:14s} rcbase {r[k]:9.4f}  annotated {a[k]:9.4f}"
                  f"  speedup {r[k] / a[k]:5.2f}x{gs}")


if __name__ == "__main__":
    main()
