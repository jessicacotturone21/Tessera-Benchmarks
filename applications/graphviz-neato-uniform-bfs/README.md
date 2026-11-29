# Graphviz neato: Dijkstra -> BFS when every edge has the same length

**Program.** Graphviz's `neato` layout (`dot -Kneato`), Graphviz commit `6752fbc5` (main, 2026-11-10). Its default
stress layout (`lib/neatogen/stress.c`, `compute_weighted_apsp_packed`) computes all-pairs shortest paths by calling
the library's `dijkstra_f` once per vertex. It does this whenever the graph declares an edge `len` attribute:
`neatoinit.c` then fills edge lengths, and stress.c picks Dijkstra over the library's BFS (`bfs`, used when there are no
lengths). It doesn't look at the values, so `neato -Elen=1.5`, or a file that sets `edge [len=2]`, gets n Dijkstra runs
even though every edge has the same length.

**Rule.** With one common length w > 0, BFS gives the same distances as Dijkstra, bit for bit. The shortest path is
the one with fewest edges, and its length is w added once per edge, which is the same float sum Dijkstra forms along
that path. Unreachable vertices stay at `FLT_MAX`, as in `dijkstra_f`. Graphviz's own `bfs` can't be reused: it writes
integer distances and marks unreachable vertices differently. So the helper has a 20-line float BFS.

`src/graph_bfs_tessera.h`, injected with `-include`:

- `dijkstra_f` is the tessera op `gv.dijkstra_f(vertex, graph, n, dist)`. It is `tessera_unchanged("graph")` and
  noescape on the graph.
- `-DTESSERA_GRAPH_BFS=1` (**per call**): `gv.dijkstra_f -> tl.sssp_checked`. Each call checks every length
  (O(vertices + edges)), then runs BFS or, if the lengths differ, the original through a volatile pointer.
- `-DTESSERA_GRAPH_BFS=2` (**amortized**): `gv.dijkstra_f -> w = tl.uniform_length(graph, n);
  tl.sssp_given_length(w, ...)`.
  - The check is a `pure_tessera_op`, so `tessera-hoist-invariant` can move it out of a loop that leaves the graph
    unchanged.
  - The header also marks stress.c's `compute_weighted_apsp_packed` `noinline`, so the loop sees `graph` as a parameter.

The check also requires no self-loops and n·w < FLT_MAX/2, so that BFS and Dijkstra agree exactly.

**The hoist needs one word in the program.** The pass moves the check only if nothing in the loop may write the
graph. The loop stores into the distance matrix, and the property analysis can rule out that those stores reach
`graph` only when `graph` is a `restrict` parameter (`mayBeShared` in `PropertyPropagation.cpp`).
- `src/stress.restrict.patch` adds that word to `compute_weighted_apsp_packed`. This is valid there: the graph is only
  read, through `graph` alone.
- Without the patch the check stays in the loop: the `tessera-hoist-norestrict` arm, checked by `build.sh`.
- A stated `tessera_assumes` on the parameter makes it trackable but doesn't help, because it is still treated as
  shared.

## Arms

All arms link the same Graphviz objects (gcc -O3, LTO). Only `stress.c` differs:

- `gxx`: the tree's own build.
- `rcbase`: stress.c through reactant-clang and the Tessera passes (`tessera_replay`), with the header injected but off.
- `tessera`: per-call rule.
- `tessera-hoist`: amortized rule, restrict patch, with `tessera-hoist-invariant` inserted after `tessera-apply-pdl`.
  `build/opt-hoist.sh` wraps `ENZYMEXLA_OPT` to do this. The pass list in `build/*.pipeline.txt` is the one
  reactant-clang reports, without the insertion.
- `tessera-hoist-norestrict`: amortized rule on stress.c as shipped (the control: the check must stay in the loop).
- `manual`: `src/stress.manual.patch` (check once before the loop, BFS inside), gcc.
- `build/apsp_micro` (`src/apsp_micro.c`): times the header's helpers against `dijkstra_f` from every source of the
  same graphs. It reports per-call check, amortized check, BFS alone and check alone. It also runs a `mixed` case where
  the last edge read has length 2w, so the check scans the whole graph and then falls back.

`setup.sh` fetches Graphviz at the pinned commit and builds a static `dot` (`-j4`). `build.sh` builds the arms and
checks the evidence:
- the per-call rule fired: 5 inlined `dijkstra_f` sites become helper calls, and no direct `dijkstra_f` call is left;
- the check precedes the loop with restrict, and is inside the loop without.

`run.sh` times everything (best of 3, `taskset -c $CPU`) and writes `results/<date>.txt`. Set `GRAPHVIZ_DIR`, or add
it to `env.sh`; the default is `$ROOT/graphviz`.

Toolchain: reactant-clang from Reactant `932c166`, and `enzymexlamlir-opt` from Enzyme-JAX `059e8b5e6`
(`arpitj/tessera-propagation-fixes`; it has `tessera-hoist-invariant`).

## Results (2026-11-12, results/2026-11-12_052421.txt, pinned to CPU 64, median of 5)

Graphs from Graphviz's `tests/graphs`, run with `-Elen=1.5`. "APSP" is neato's own "Calculating shortest paths"
timer, with 10 ms resolution.

| graph (n, edges) | rcbase total | APSP rcbase | APSP tessera (per call) | APSP tessera-hoist | APSP manual | total rcbase / tessera-hoist |
|---|---|---|---|---|---|---|
| b100 (1463, 5806) | 5.65 s | 0.15 s | 0.04 s | 0.03 s | 0.02 s | 1.02x |
| b103 (944, 2438) | 2.27 s | 0.05 s | 0.01 s | 0.01 s | 0.01 s | 1.02x |
| root (1054, 1083) | 1.96 s | 0.06 s | 0.01 s | 0.00 s | 0.00 s | 1.03x |

- **Outputs.** Every arm's `-Tplain` output (positions and edge routes) is byte-identical to gxx's on all six inputs.
  - This includes `Heawood.gv`, where the lengths are 2.5 and 1, so the check fails and the helper falls back to
    Dijkstra.
  - It also includes `ER.gv` (uniform `len`, tiny) and b100 without `len` (neato already uses BFS there).
- **The shortest-path phase gets 4–6x faster or more (the timer bottoms out at 10 ms), but the whole run gains only
  2–3%.** Stress majorization (200 iterations, O(n²) each) takes about 97% of the run.
- gxx and rcbase are within 1% of each other in total (on the 2026-11-10 VM, gxx and manual were 5–6% slower).

**Check cost** (`apsp_micro`, all n sources, seconds, best of 3 inside the program):

| graph | Dijkstra | per call (check+BFS) | amortized | BFS alone | check alone, per call | mixed: per call vs Dijkstra |
|---|---|---|---|---|---|---|
| b100 | 0.144 | 0.057 | 0.022 | 0.022 | 23 µs | 0.179 vs 0.145 (+24%) |
| b103 | 0.051 | 0.015 | 0.006 | 0.006 | 10 µs | 0.061 vs 0.051 (+18%) |
| root | 0.056 | 0.008 | 0.003 | 0.003 | 4.5 µs | 0.061 vs 0.056 (+9%) |

- **The check costs more than the BFS** (both read every edge once; the check also compares lengths). Done per call,
  it cuts the gain to 2.5–7.5x instead of 6.5–19x over Dijkstra.
- **When the lengths differ, a failing check adds 9–24% to each Dijkstra call.** Amortized, it is one O(edges) scan per
  layout, which can't be measured.
- **The check dominates the helper's own cost whenever the property holds.** It matters for the end result only
  relative to Dijkstra: it costs about one and a half BFSs, while Dijkstra costs 6–19 BFSs here.

## Caveats

- **Small end-to-end effect.** Real, but small in this program. Dijkstra is 2–3% of a neato stress run on these
  graphs.
- **Inputs.** The uniform lengths come from `-Elen=1.5` on Graphviz's own test graphs, a documented, ordinary usage.
  None of the shipped test graphs that set `len` is both uniform and large.
- **SGD mode.** neato `-Gmode=sgd` always uses `dijkstra_sgd`, even with no lengths at all. Its shortest paths are
  about 10% of the run, so the headroom is larger. It was not done: SGD's terms come out in Dijkstra's heap order and
  are then shuffled, so a BFS gives a different (still valid) layout, not an identical one.
- **Memoizing the check per graph object** was not built. A sound invalidation needs to know that no edge length
  changed, and in C that means re-reading them, which is the check itself.
- **A cross-run profile** was not built. The guard would still have to be the full check to be sound, so a profile
  could only skip the check at call sites where the property never held.
- **DAG -> topological-order shortest paths:** not found in a real program (see RESULTS.md).
