# OpenBLAS: Linnea's kernel choices as Tessera rules

Five C programs call only OpenBLAS's general routines (`dgemm`, `dgemv`, `dgesv`), as a non-expert would. The rules in
`src/tessera_openblas.h` mirror the kernel-selection rules of the linear algebra compiler Linnea (revision `c8fb5d1`)
and choose the specialized routine when a stated fact allows it. OpenBLAS is the unmodified binary from the
`scipy-openblas32` 0.3.34.0.0 wheel (`SCIPY_OPENBLAS_DIR` in `env.sh`; its symbols carry a `scipy_` prefix).

| rule | condition | original call | replacement | Linnea kernel |
|---|---|---|---|---|
| L1 | `SPD(a)` | `dgesv` | `dposv` | POSV |
| L2 | `triangular_{lower,upper}(a)` | `dgesv` | `dtrtrs` | TRSM |
| L3 | AᵀA, β = 0 (CBLAS codes, `lda == ldb`) | `dgemm` | `dsyrk`; `tl_symmetrize` | SYRK |
| L4 | `triangular_upper(a)`, β = 0 | `dgemm` | `dlacpy`; `dtrmm` | TRMM |
| L5 | `diagonal(b)`, β = 0 | `dgemm` | `tl_dgmm` | diagonal scaling |
| L6 | `diagonal(a)` | `dgesv` | `tl_diagsv` | diagonal solve |

The `dgesv` rules rely on a contract the header states: the caller reads only the solution in `b`; the factors left
in `a` and the pivots are scratch.

| program | computation | stated facts | rules |
|---|---|---|---|
| `ols` (Linnea Example 01) | b = (XᵀX)⁻¹Xᵀy | `SPD(G)` | L3, L1 |
| `gls` (Example 02) | z = (XᵀS⁻¹X)⁻¹XᵀS⁻¹y | `SPD(Sc)`, `SPD(M)` | L1, L1 |
| `opt` (Example 03) | x = W(Aᵀ(AWAᵀ)⁻¹b − c) | `diagonal(W)`, `SPD(Mm)` | L5, L1 |
| `tri` | X = L⁻¹B, Y = UB | `triangular_lower(L)`, `triangular_upper(U)` | L2, L4 |
| `diag` | X = D⁻¹B | `diagonal(D)` | L6 |

The sources come from the `lchelini/tessera-linnea` branch of Enzyme-JAX (`examples/tessera/openblas`, commit
`66534efc`). `src/bench.c` there printed only the median. Here it also prints every rep's time, and `nocheck` skips
the reference check. The check is the slow part at the large sizes, and it runs after the timed reps.

## Arms

| arm | build |
|---|---|
| `base` | reactant-clang -O2, Tessera pipeline off (`DISABLE_REACTANT=1`) |
| `norules` | the pipeline, rules removed (`-DTESSERA_NO_RULES`): the MLIR round trip alone |
| `nofacts` | the pipeline and rules, stated facts removed (`-DNO_FACTS`) |
| `tessera` | the pipeline, rules and facts |

`./build.sh` builds the four arms and checks the calls each program makes in the final binaries:

- **`tessera`:** all nine eligible calls are rewritten. No run-time guard is left: every condition folds to true, and
  LLVM removes the fallback branch.
- **`nofacts`:** only L3 fires.
- **`norules`:** calls the same routines as `base`.

Two details of the binaries:

- `tl_diagsv` is inlined into `diag`.
- `base` keeps one call per stated fact, to an empty `__tessera_fact_N`.

```
./build.sh
./run.sh [runs]     # THREADS="1 16" by default; also 8. results/<date>_<time>.{txt,csv}
```

## Protocol

| threads | pinned to | before each run, waits until idle |
|---|---|---|
| 1 | CPU 64 | its chiplet |
| 8 | CPUs 64–71 (one chiplet) | that chiplet |
| 16 | CPUs 64–79 (two chiplets) | both chiplets |

Each configuration gets 5 runs per arm, with the arms interleaved. Each run is one process that times its program 7
times. The process reports the median of the 7 (the first rep is a cold start). The tables give the median
[min, max] of the 5 runs.

The first run of each arm computes the relative residual or error of every result against naive, BLAS-independent
loops. That makes 160 checks: 20 configurations × 4 arms × 2 thread counts.

`posv_vs_gesv` times `dgesv` and `dposv` alone on GLS's two systems (min of 21).

## Results (2026-11-12)

`results/2026-11-12_150859.txt` (raw), `.csv` (medians), `.png` (the paper's figure) and `.tex` (its table rows),
made by `src/plot.py` (matplotlib; `$ROOT/tessera-bench-deps/plot-venv`). Speedup of `tessera` over `base`, sizes 1–4:

| program | (n, m) | 1 thread | 16 threads |
|---|---|---|---|
| OLS | (500, 250) … (4000, 2000) | 1.82, 1.92, 1.95, 1.93x | 1.42, 1.66, 1.43, 1.43x |
| GLS | (500, 125) … (3000, 750) | 1.30, 1.36, 1.31, 1.33x | 2.35, 1.91, 1.55, 1.49x |
| optimization | (500, 250) … (4000, 2000) | 2.56, 2.65, 2.70, 2.69x | 1.72, 1.82, 1.80, 2.00x |
| triangular | (500, 250) … (4000, 2000) | 2.55, 2.62, 2.59, 2.58x | 3.91, 2.65, 2.42, 2.03x |
| diagonal | (500, 250) … (4000, 2000) | 64.5, 106, 156, 243x | 48.7, 44.3, 37.3, 43.8x |

- **Controls:** `norules` runs 0.98–1.03x the time of `base` in all 40 configurations. `nofacts` speeds up OLS
  (L3 alone) 1.51–1.67x at 1 thread and 0.87–1.07x at 16 threads. The other programs' `nofacts` runs are within
  0.98–1.02x.
- **Correctness:** the largest relative residual or error in the 160 checks is 2.2e-15, in `base` as in `tessera`.
- **Threads:** 16 threads make the original programs 4.2–10.1x faster at size 4.
- **GLS:** no configuration is slower. The 0.49x of GLS at size 1 with 16 threads, measured on the collaborator's
  Ryzen 9 7950X, does not reproduce: it is 2.35x here. `posv_vs_gesv` explains the gain. At 16 threads, `dgesv` on
  the 500 × 500 system with 126 right-hand sides takes 3.9 ms, no faster than with one thread (3.9 ms), while `dposv`
  drops from 2.9 to 1.6 ms. On the 125 × 125 system, `dgesv` takes 0.54 ms at 16 threads against 0.07 ms at one;
  `dposv` takes 0.04 ms at both.
- **Platform:** OpenBLAS (DYNAMIC_ARCH) runs its SkylakeX kernels on this processor.
