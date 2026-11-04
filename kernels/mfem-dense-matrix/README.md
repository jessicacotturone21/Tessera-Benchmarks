# MFEM small dense matrices: which rewrites are worth having

Experiments on MFEM's `DenseMatrix` at the sizes finite-element codes use per quadrature point (3x3) and per element
(n = 8–125). MFEM built with `MFEM_USE_LAPACK=YES` sends every Invert, Mult and MultAtB to LAPACK/BLAS, even for 3x3,
while it already ships small-matrix fast paths it uses only without LAPACK. Most of the files here are gate
experiments: they decide whether a rewrite is worth writing, before any annotation work.

The rules are in `src/tessera_mfem_dense_rules.hpp`; the MFEM functions they match are annotated in MFEM's `densemat.hpp`
and `kernels.hpp` (`../../annotations/mfem.patch`). [../exaconstit-defgrad](../exaconstit-defgrad) uses the same header.

```
if a, b, c all 3x3 (or 2x2), Mult(b, c, a)    -> kernels::Mult(3, 3, 3, b.Data(), c.Data(), a.Data())
if A, B, C all 3x3 (or 2x2), MultAtB(A, B, C) -> kernels::MultAtB(3, 3, 3, ...)
                             MultABt(A, A, C) -> MultAAt(A, C)
y = x; y.Invert()  -> CalcInverse(x, y)       does not fire yet (see the header)
```

The sizes live in the DenseMatrix objects, so each rewritten call becomes a run-time size check: MFEM's kernel on one
side, the original call on the other.

```
./build.sh                # builds everything, runs fallback_test
./run.sh [experiment ...]
```

| file | arms | what it measures | recorded result |
|---|---|---|---|
| `mfem_defgrad_kernel.cpp` | gxx, rcbase, annotated | ExaConstit's deformation-gradient loop, standalone, under the rules above | **4.8x** (346 → 73 ns/qpt) with the earlier rules, which also rewrote Invert. With today's header (Invert not rewritten) a 2026-10-30 smoke run gave **1.07x** (142 → 133 ns/qpt) |
| `fallback_test.cpp` | annotated | both branches of every guard, against a hand-computed reference | passes |
| `mfem_invert_gate.cpp` | g++ | CalcInverse vs Invert() at 3x3 | 6–8x (two heap allocations and three LAPACK calls vs ~30 flops) |
| `mfem_invert_tiers.cpp` | g++ | stack LUFactors vs Invert() for n ≥ 4 | ~1.16x for n = 4–15; crossover at n = 16–20; 0.83x at 64 |
| `mfem_kernel_headroom.cpp` | g++ | what is left in the defgrad loop after Invert: the gemm calls on 3x3 / 8x3 | see the file |
| `mfem_spd_factor.cpp` | g++ | Cholesky vs LU (DenseMatrixInverse's spd flag) | factor only: 1.32x (n = 8), 2.26x (27), 2.00x (64), 2.08x (125). Factor and materialize the inverse: 1.58x, 3.18x, then **0.53–0.88x** for n ≥ 64 (MFEM's LU inverse has no LAPACK path, its Cholesky one does) |
| `mfem_rap_fusion.cpp` | g++ | **negative:** Transpose; Mult; Mult → RAP | MFEM's RAP is the same three calls, not a fused kernel: 0.89–1.31x with no trend, bit-identical output |

Through the rewrite (`historical/mfem_invert_tiers_rewrite.cpp`, rcbase/annotated, earlier rules): Invert → closed form
is 3.50x at n = 3, stack LU is 1.30–1.87x for n = 6–15 (1.01x at n = 4, unexplained), and the fallback at n = 16, 20 is
1.00x. The gate numbers (g++, hand-written helpers) say whether a rewrite is worth doing; only the rcbase/annotated
numbers say what the rewrite delivers.

## historical/

Two experiments that `build.sh` does not build:

- `mfem_invert_tiers_rewrite.cpp` needs the earlier rules header, which had the Invert tiers and wrapper functions
  (`historical/pre_guarded_rules/`).
- `mfem_inv_solve_bench.cpp` (`mult(invert(a), b, x) -> linear_solve(a, b, x)`) still uses the retired
  `x:byref:result` annotation spelling, so its rule does not fire. Its LAPACK counterpart is
  [../lapack-inverse-to-solve](../lapack-inverse-to-solve).

The defgrad loop's 4.8x was measured with an MFEM built with LAPACK, where every 3x3 product is a dgemm call. In
ExaConstit's own MFEM (no LAPACK) the same rules buy far less; see [../exaconstit-defgrad](../exaconstit-defgrad).
