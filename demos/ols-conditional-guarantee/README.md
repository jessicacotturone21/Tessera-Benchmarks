# OLS: deriving SPD(XᵀX) from full column rank, instead of stating it

```
src/tessera_openblas_cond.h   dgemm guarantees  SPD(C) if FullColumnRank(A) && A == B && lda == ldb &&
                              Order == 101 && TransA == 112 && TransB == 111 && alpha > 0.0 && beta == 0.0
                              (plus annotate("tessera_noescape=A,B,C"))
                              rule L1: if SPD(a), lapack.gesv -> lapack.posv          (LU -> Cholesky)
src/bench_cond.c, ols()       G = XᵀX (dgemm); b = Xᵀy (dgemv); dgesv(G, b)
                              FACT("FullColumnRank(X)"), and G is `double *restrict`
```

Ordinary least squares, b = (XᵀX)⁻¹Xᵀy, is `ols()` in the paper's OpenBLAS case study (Linnea's Example01).
In the paper's version, `src/bench.c`, the program states `FACT("SPD(G)")` right after the `dgemm` that forms G,
and rule L1 turns `dgesv` into `dposv`. Here the program states only what it knows about its data, that X has full
column rank. A conditional guarantee on `dgemm` in the library header turns that into SPD(G), and the same rule
fires.

`src/bench.c` and `src/tessera_openblas.h` are the paper's OpenBLAS artifact, byte for byte (Jessica's code;
scipy-openblas32 0.3.34, symbols prefixed `scipy_`). `src/bench_cond.c` differs from `bench.c` in three lines
(`build.sh` checks this with `same_but`): the header it includes, `FACT("SPD(G)")` replaced by
`FACT("FullColumnRank(X)")`, and `double *G` made `double *restrict G`. `src/tessera_openblas_cond.h` is the paper's
header plus the guarantee and the noescape annotation on `dgemm` (also checked by `build.sh`).

## Why full column rank gives SPD(XᵀX)

G = XᵀX is symmetric. For any vector v, vᵀGv = (Xv)ᵀ(Xv) = ‖Xv‖² ≥ 0, and it is 0 only when Xv = 0. If X has full
column rank, its columns are linearly independent, so Xv = 0 only for v = 0. Hence vᵀGv > 0 for every v ≠ 0: G is
positive definite. Scaling by alpha > 0 keeps that; beta == 0 means C is overwritten, not added to.

The other conditions make sure the call really computes AᵀA: the same matrix on both sides (`A == B`, `lda == ldb`),
row-major, the first operand transposed and the second not (`TransA == 112`, `TransB == 111`). Full *row* rank is
not enough: a wide X (fewer rows than columns) can have full row rank and a singular XᵀX, which is why the property
is `FullColumnRank` and not `FullRank`. A size condition (rows ≥ columns) can't replace it, because in `ols()` the
sizes are known only at run time and the conditions are checked at compile time.

Two more things must hold for the derived fact to still be true at `dgesv`: nothing may write G in between. That
needs `restrict` on G (otherwise G could alias b, which `dgemv` writes) and `tessera_noescape` on `dgemm` (otherwise
`dgemm` could keep a pointer to C). The reactant-clang plugin used here does not pass Clang's own `noescape` attribute
through, hence `annotate("tessera_noescape=A,B,C")`.

## Arms

All arms go through the same pipeline (`tessera_replay` in `env.sh`: reactant-clang imports, `ENZYMEXLA_OPT` runs
reactant-clang's pass list, `MLIR_TRANSLATE`, then compile), `-O2 -std=gnu11`, linked with gcc against
scipy-openblas32.

| arm | source | `ols()` calls after the passes |
|---|---|---|
| rcbase | `bench.c -DTESSERA_NO_RULES` (no rules, the control) | dgemm, dgemv, **dgesv** |
| stated | `bench.c`, the paper's version: `FACT("SPD(G)")` | dsyrk + tl_symmetrize, dgemv, **dposv** |
| derived | `bench_cond.c`: `FACT("FullColumnRank(X)")` + conditional guarantee | dsyrk + tl_symmetrize, dgemv, **dposv** |
| neg_nofact | `bench_cond.c` without the fact | dsyrk + tl_symmetrize, dgemv, **dgesv** |
| neg_norestrict | G not `restrict` | dsyrk + tl_symmetrize, dgemv, **dgesv** |
| neg_noescape | header without `tessera_noescape` (made by `build.sh`) | dsyrk + tl_symmetrize, dgemv, **dgesv** |
| neg_beta1 | `dgemm(..., beta = 1, G)`: C = XᵀX + C | dgemm, dgemv, **dgesv** |
| neg_xxt | `dgemm(NoTrans, Trans)`: X Xᵀ | dgemm, dgemv, **dgesv** |

Each `neg_*.c` is `bench_cond.c` with one change (checked with `same_but`). `build.sh` fails unless stated and derived
call `dposv` and not `dgesv` in `ols()`, and rcbase and every negative call `dgesv` and not `dposv`; the call lists are
in `results/build-2026-11-12.txt`. (The rule arms still contain one `dgemm` in `ols()`: the else branch of rule L3's
guard, which the passes fold to a constant `true` too late for the branch to be removed. It never runs.)

Note that the paper's rule set includes **L3, gemm(AᵀA) → dsyrk + mirror**, which needs no fact (its conditions are
only on the call's arguments). It fires in stated, derived and the first three negatives. So the
speedup of stated and derived over rcbase is L3 (syrk) and L1 (posv) together; `neg_nofact` has L3 alone, so
rcbase ÷ neg_nofact is the part that does not depend on the fact.

```
source env.sh overrides; ./build.sh    # builds every arm, checks the solver in ols()
./run.sh [runs]                        # results/<date>.txt
```

`run.sh` runs `ols_<arm> ols n m 7` per run: the program times `ols()` 7 times and prints the median (the paper's
statistic) and the relative residual ‖G₀b − Xᵀy‖ / (‖G₀‖‖b‖), with G₀ and Xᵀy formed by naive loops, independent of
BLAS. Arms are interleaved within each run; one OpenBLAS thread, pinned with `taskset`. neg_beta1 and neg_xxt compute
something else (with G uninitialised for beta = 1), so they are built and checked but not run.

## Results

2026-11-12, arpitj-dev, `taskset -c 11`, 1 OpenBLAS thread, load average 3–4. Best of 3 runs, each the median of
7 timings of `ols()`; speedup = rcbase ÷ arm (`results/2026-11-12.txt` also has the median of the 3 runs).

| size (n×m) | rcbase s | stated s | derived s | stated | derived | neg_nofact | neg_norestrict | neg_noescape |
|---|---|---|---|---|---|---|---|---|
| 500×250 | 0.00223 | 0.00146 | 0.00139 | 1.53x | 1.60x | 1.35x | 1.39x | 1.28x |
| 1000×500 | 0.0139 | 0.00779 | 0.00828 | 1.78x | 1.68x | 1.36x | 1.39x | 1.29x |
| 2000×1000 | 0.111 | 0.0608 | 0.0621 | 1.82x | 1.78x | 1.48x | 1.54x | 1.45x |
| 4000×2000 | 0.789 | 0.435 | 0.441 | 1.81x | 1.79x | 1.40x | 1.44x | 1.43x |

- Deriving SPD(G) from `FullColumnRank(X)` gives the same speedup as stating SPD(G), within noise.
- The negatives keep `dgesv` (checked by build.sh) but still get the fact-free rule L3 (`gemm` of X with itself
  → `syrk`), so their 1.3–1.5x is the syrk part; the rest of the stated/derived gain is `dposv` instead of `dgesv`.
- Relative residuals are 6–7e-17 in every arm and the same between stated and derived.

## Caveats

- The toolchain is not the paper's. The paper's numbers were built with Enzyme-JAX `lchelini/tessera-linnea`
  (d47759c4); conditional guarantees and restrict handles are on `arpitj/tessera-propagation-fixes` (commits
  `e2cd36072`, `215d73170`, `cb32c5abf`). This run used the `enzymexlamlir-opt` built 2026-11-09 09:56 from that branch,
  and the Oct-27 reactant-clang only to import (see the `#` lines of the results files).
- The paper's baseline ("plain") was reactant-clang with its pipeline disabled; rcbase here goes through the same
  Tessera pipeline as the other arms, with the rules compiled out.
- FullColumnRank(X) is a statement by the programmer, as SPD(G) was; the gain is that it is a fact about the input
  data rather than about an intermediate. Tessera does not check it. The test data is random (uniform in ±0.5), so X
  has full column rank with probability 1. In floating point, a very ill-conditioned X (cond(X)² near 1/ε) can give a
  computed XᵀX that is not numerically positive definite and `dposv` would fail; that holds for the stated fact too.
- Every rule arm keeps a dead `dgemm` behind L3's guard, `cond_br true` in the final IR; it is never executed.
- Shared VM: other jobs ran on other cores during the measurement (load in the results file).
