"""Summarize run.sh examples: medians, Tessera speedup per library, -march gain."""
import os
import re
import statistics as st
import sys
from collections import defaultdict

res, run = sys.argv[1], sys.argv[2]
times = defaultdict(list)
iters = {}
for line in open(res):
    m = re.match(r"round \d+ bench (\S+) config (\S+) lib (\S+) arm (\S+) (.*)", line)
    if not m:
        continue
    key, rest = m.groups()[:4], m[5]
    t = re.search(r"wall (\S+) iterations (\d+)", rest)
    if not t or not t[1]:
        continue
    times[key].append(float(t[1]))
    iters[key] = t[2]


def values(path):
    try:
        lines = open(path).read().split("\n")
    except OSError:
        return None
    if path.endswith(".gf"):
        i = next(k for k, l in enumerate(lines) if l.startswith("Ordering"))
        lines = lines[i + 1:]
    return [float(x) for x in lines if x.strip()]


def max_diff(bench, config, lib):
    paths = [f"{run}/{bench}/{config}/{lib}/{arm}/sol.gf" for arm in ("rcbase", "annotated")]
    u, v = map(values, paths)
    if not u or not v:
        return "n/a"
    return f"{max(abs(x - y) for x, y in zip(u, v)) / max(abs(x) for x in u):.1e}"


med = {k: st.median(v) for k, v in times.items()}
print("\n# medians (s), wall time of the run")
print("# speedup = rcbase / annotated; march gain = rcbase noarch / rcbase native")
print(f"{'bench':10s} {'config':18s} | {'noarch rc':>9s} {'annot':>7s} {'speedup':>7s} |"
      f" {'native rc':>9s} {'annot':>7s} {'speedup':>7s} | {'march':>6s} | iters  max diff (noarch, native)")
for b, c in dict.fromkeys(k[:2] for k in med):
    row = [b, c]
    def get(lib, arm):
        return med.get((b, c, lib, arm))
    nr, na, vr, va = get("noarch", "rcbase"), get("noarch", "annotated"), get("native", "rcbase"), get("native", "annotated")
    its = {iters.get((b, c, l, a)) for l in ("noarch", "native") for a in ("rcbase", "annotated")}
    print(f"{b:10s} {c:18s} | {nr:9.2f} {na:7.2f} {nr / na:6.2f}x | {vr:9.2f} {va:7.2f} {vr / va:6.2f}x |"
          f" {nr / vr:5.2f}x | {'/'.join(sorted(its)):5s}  {max_diff(b, c, 'noarch')}, {max_diff(b, c, 'native')}")
