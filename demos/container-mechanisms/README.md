# Container mechanisms: facts, kills, split rules and hoisting on a small container library

**The library and the programs are ours.** `src/tvec.h` (with `src/tvec_impl.h`) is a small C++ container library
written for this experiment: `IntVec`, `IntHeap` and `IntFlatSet`, thin non-template wrappers over `std::vector`
with Tessera annotations and rules in the header. The five programs in `src/` are synthetic. They were written to
exercise one mechanism each, not taken from an application. Read the speedups as "what the mechanism buys when
it applies", not as gains on real code. The paper's §5.1 "The Running Example: Containers" cites these programs.

## Programs, rules and facts

All the rules are `#pragma optimize` lines in `src/tvec.h`. `-DNO_RULES` removes every rule; the annotations
(`tessera_op`, guarantees, `pure_tessera_op`) stay.

| program | what the program does | fact / rule that fires | control (`-DKILL`) |
|---|---|---|---|
| `s1_sorted_lookup` | fill, `sort()`, then `contains(x)` in a loop | `sort()` guarantees `sorted(this)`; `if sorted(this), contains -> binary_search` | `push_back(-1)` after the sort ends `sorted`: no binary search |
| `s1b_hoisted_check` | vector filled by an opaque function (no fact); `contains(x)` in a loop | split rule `contains -> s = is_sorted(); contains_if(s, x)`; `is_sorted` is a pure op and leaves the loop (`tessera-hoist-invariant`) | `push_back` inside the loop: the check must stay in the loop |
| `s3_set_algebra` | sort `a` and `b`, `set_intersect(a, b, out)`, then `out.contains(x)` in a loop | `if sorted(a) && sorted(b), set.intersect -> set.intersect_sorted`; conditional guarantee `sorted(out) if sorted(a) && sorted(b)` turns `out.contains` into `binary_search` | `b.push_back(-1)` ends `sorted(b)`: neither rewrite |
| `s6_heap` | `make()`, `max()`, `push_back` (ends the heap), `max()`, `make()`, then `push()` + `max()` in a loop | `make()`/`push()` guarantee `heap(this)`; `if heap(this), heap.max -> heap.front` | built in: the `max()` after `push_back` must stay `max` |
| `s7_hash_index` | each query builds a hash index, looks up one value, frees the index | no rule: `build_index` is a pure op and `free` is annotated, so `tessera-hoist-invariant` moves the build before the loop and the free after it | `push_back` inside the loop: build and free stay in the loop |

In `s1` and `s3` the Tessera arm also rewrites `sort()` to `sort_if_needed()` (`vec.sort(this) ->
vec.sort_if_needed(this)`, which skips the sort when the vector is already sorted). It still guarantees
`sorted(this)`. On these random inputs it costs one early-exiting `is_sorted` scan.

## Arms

All arms compile the same source with the same flags (`-O2 -std=c++17`).

- `rcbase`: built with `-DNO_RULES`, through reactant-clang and the pass pipeline it reports, without
  `tessera-hoist-invariant`. This is the control.
- `tessera`: the rules on, with the same pipeline plus `tessera-hoist-invariant` after `tessera-apply-pdl`
  (`build/opt-hoist.sh`, as in `applications/graphviz-neato-uniform-bfs`). That pass list is exactly the one the
  first measurements used (`conditional-ols/out/full_pipeline_hoist.txt`).
- `plain`: reactant-clang with `DISABLE_REACTANT=1`, i.e. clang -O2 without the MLIR pipeline. The first
  measurements used this as their baseline (`stdlib-bench/out/times2.txt`, the numbers the paper first quoted). It is
  kept so that both baselines can be compared.

The headline speedup is rcbase ÷ tessera.

```
./build.sh   # builds 9 programs x 3 arms into build/, checks every rewrite (results/calls.txt)
./run.sh     # best of 3, pinned to CPU $CPU; writes results/<date>.txt
```

## Evidence that the rewrites fired, and only where expected

`build.sh` reads `main` in the IR right after `tessera-apply-pdl` (and after `tessera-hoist-invariant` for the
`tessera` arm), where loops are still structured. It records each Tessera call with its loop depth. It also lists
the library calls left in `main` in the final IR. If any expectation fails, the build fails. All 18 checks pass;
`results/calls.txt` has the full listing:

- **s1:** `binary_search@1` (rcbase: `contains@1`).
- **s1 kill:** no `binary_search`; `is_sorted@0` and `contains_if@1` (the split rule, with the check hoisted).
- **s1b:** `is_sorted@0`, `contains_if@1`. **s1b kill:** `is_sorted@1`, so it is not hoisted.
- **s3:** `set.intersect_sorted@0`, `binary_search@1`. **s3 kill:** `set.intersect@0` and no `binary_search`.
- **s6:** `front@0 max@0 front@1` (rcbase: `max` three times).
- **s7:** `build_index@0 lookup@1 free@0` (rcbase and kill: everything at depth 1).

## Results (results/2026-11-12.txt)

Whole-program wall time, best of 3, arms interleaved, `taskset -c 10`. The machine is a shared 24-thread VM;
its load average was 11.0 before the run and 11.0 after. The sizes are those of the first measurements. Every arm
printed the same output for every row.

| program | size | rcbase s | tessera s | speedup | plain s | plain ÷ tessera |
|---|---|---|---|---|---|---|
| s1_sorted_lookup | 1000 100000 | 0.0270 | 0.0058 | 4.65x | 0.0420 | 7.22x |
| s1_sorted_lookup | 100000 10000 | 0.2292 | 0.0117 | 19.64x | 0.3748 | 32.12x |
| s1_sorted_lookup | 1000000 1000 | 0.3103 | 0.0945 | 3.28x | 0.4541 | 4.80x |
| s1_sorted_lookup_kill | 100000 10000 | 0.2252 | 0.2306 | 0.98x | 0.3715 | 1.61x |
| s1b_hoisted_check | 1000 100000 | 0.0264 | 0.0064 | 4.11x | 0.0397 | 6.19x |
| s1b_hoisted_check | 100000 10000 | 0.2252 | 0.0045 | 49.53x | 0.3696 | 81.27x |
| s1b_hoisted_check | 1000000 1000 | 0.2346 | 0.0111 | 21.05x | 0.3773 | 33.85x |
| s1b_hoisted_check_kill | 1000 100000 | 0.9300 | 3.4043 | 0.27x | 1.5519 | 0.46x |
| s1b_hoisted_check_kill | 100000 2000 | 0.0494 | 0.1370 | 0.36x | 0.0761 | 0.56x |
| s3_set_algebra | 20000 | 0.1836 | 0.0068 | 26.94x | 0.1519 | 22.30x |
| s3_set_algebra | 50000 | 1.1426 | 0.0128 | 88.95x | 0.9259 | 72.09x |
| s3_set_algebra_kill | 20000 | 0.1843 | 0.1847 | 1.00x | 0.1528 | 0.83x |
| s6_heap | 1000000 | 0.1218 | 0.0332 | 3.67x | 0.1174 | 3.53x |
| s6_heap | 10000000 | 1.3422 | 0.3461 | 3.88x | 1.2907 | 3.73x |
| s7_hash_index | 10000 10000 | 0.4796 | 0.0035 | 137.92x | 0.4882 | 140.38x |
| s7_hash_index | 100000 1000 | 0.7850 | 0.0060 | 131.86x | 0.7936 | 133.30x |
| s7_hash_index_kill | 10000 1000 | 0.0554 | 0.0543 | 1.02x | 0.0562 | 1.03x |

An earlier run the same evening, 2 minutes before this one, agreed within a few percent on every row.

**Against the first measurements.** The plain ÷ tessera column reproduces `times2.txt`: s1 4.8–32x (was
4.6–31x), s1b 6.2–81x (5.8–69x), s1b kill 0.46–0.56x (0.47–0.57x), s3 22–72x (21–64x), s3 kill 0.83x (0.84x),
s6 3.5–3.7x (3.4–3.7x), s7 133–140x (123–125x), s7 kill 1.03x (0.98x). The larger ratios move most because the
tessera times there are 3–12 ms of whole-program time.

That plain baseline mixes two effects, though. In the same-pipeline comparison (rcbase), the linear scans in s1 and
s1b run about 1.6x faster than under plain clang, and `set_intersect` in s3 runs about 1.2x slower. The cause is
only the pipeline's code generation: no rule fires in rcbase. Against rcbase, the effect of the rewrite alone is
s1 3.3–20x, s1b 4.1–50x, s1b kill 0.27–0.36x, s3 27–89x and s3 kill 1.00x. s6, s7 and the s7 kill control are
the same under both baselines.

## Why s1_sorted_lookup_kill showed 1.60x

The fact does not survive the `push_back`, and the speedup is not Tessera's.

- **The binary-search rewrite does not fire.** The final IR of `s1_sorted_lookup_kill_tessera` has no
  `binary_search` call. Tessera reports `optimization rule 'if sorted(this), vec.contains(this, x) ->
  vec.binary_search(this, x)' was not applied here: could not show sorted(this)` (`results/s1_kill_remarks.txt`).
  In the IR, `sorted` is still attached to the vector going *into* the `push_back(-1)`, but not after it.
- **What does fire:** the split rule turns `contains` into `is_sorted` + `contains_if`, and the check is hoisted
  (`is_sorted@0`, `contains_if@1`). On this vector `is_sorted` returns false, because -1 is the last element. So
  `contains_if` runs the same linear `std::find` as `contains`.
- **The 1.6x is the baseline's code generation.** Tessera vs rcbase is 0.98x; plain vs Tessera is 1.61x. The
  rcbase arm has no rules and calls `contains`, yet it is as fast as the Tessera arm. `std::find` comes out of the
  reactant pipeline as different machine code from plain clang -O2: 107 instructions vs 57 for `contains`, with a
  different loop shape. It runs about 1.6x faster here. Only the pipeline differs; the source is the same.

The same artifact inflates the plain-baseline ratios of s1 and s1b, and it deflates those of s3, where the
pipeline makes `set_intersect` slower. That is why `rcbase` is the headline baseline here.

## Caveats

- **Synthetic.** The library and the programs are ours, written to show the mechanisms. The member functions are
  `noinline` so that the calls survive until Tessera sees them.
- **Whole-program times.** The times include process start-up, input generation, and the sort or heap build. The
  Tessera times at the largest speedups are 3–12 ms, so those ratios are sensitive to a millisecond of noise.
- **Load.** The VM is shared (24 threads, load average about 11 during the runs). The single-threaded runs were
  pinned to CPU 10, which no other job used. `MAX_LOAD` was raised to 16 for `tessera_wait_quiet`, because the load
  stayed above the default of 8.
- **The kill controls show the cost of a check that cannot be hoisted.** In s1b kill the vector changes in every
  iteration, so the O(n) `is_sorted` check runs per query and the Tessera arm is 3–4x slower than rcbase. The split
  rule pays off only when the check can leave the loop.
- **Toolchain.** The `enzymexlamlir-opt` binary was built on 2026-11-09 at 09:56. The Enzyme-JAX checkout it was
  built from (recorded in the results file) now has a HEAD dated 2026-11-09 23:05, plus one modified file. So the
  binary corresponds to an earlier state of that branch. The header uses `tessera_readonly`, not
  `tessera_unchanged`, because the clang plugin in this reactant-clang predates the rename.
