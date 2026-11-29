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

Results: `results/2026-11-12_1408*_<experiment>.txt` (2026-11-12), against MFEM built with LAPACK
(`$MFEM_LAPACK_DIR`), pinned to CPU 64, one run of each experiment (each times its own repetitions).

| file | arms | what it measures | result |
|---|---|---|---|
| `mfem_defgrad_kernel.cpp` | gxx, rcbase, annotated | ExaConstit's deformation-gradient loop, standalone, under the rules above | **1.00x** (328.7 → 329.0 ns/qpt): with today's toolchain the size-guarded Mult/MultAtB rules do not fire in this loop (the same happens in [../exaconstit-defgrad](../exaconstit-defgrad)), though `fallback_test` shows the guards work. Earlier: **4.8x** (346 → 73 ns/qpt) with the earlier rules, which also rewrote Invert, and 1.07x in a 2026-10-30 smoke run with today's header |
| `fallback_test.cpp` | annotated | both branches of every guard, against a hand-computed reference | passes |
| `mfem_invert_gate.cpp` | g++ | CalcInverse vs Invert() at 3x3 | **14.6x** (201.5 vs 13.8 ns; two heap allocations and three LAPACK calls vs ~30 flops) |
| `mfem_invert_tiers.cpp` | g++ | stack LUFactors vs Invert() for n ≥ 4 | 0.91–1.07x for n = 4–15 (no gain); from n = 20, where the helper falls back to Invert, stack LU would lose (0.71–0.94x), so the fallback is right |
| `mfem_kernel_headroom.cpp` | g++ | what is left in the defgrad loop after Invert: the gemm calls on 3x3 / 8x3 | Invert rewrite alone 3.30x (346 → 105 ns/qpt); with the gemm rewrites too 5.78x (60 ns/qpt): the gemm rewrites add 1.75x |
| `mfem_spd_factor.cpp` | g++ | Cholesky vs LU (DenseMatrixInverse's spd flag) | factor only: 1.63x (n = 8), 1.89x (27), 2.06x (64, 125, 216). Factor and materialize the inverse: 0.83x (8), then 1.30–1.90x for n = 27–216 |
| `mfem_rap_fusion.cpp` | g++ | Transpose; Mult; Mult → RAP | 1.32x, bit-identical output. Earlier runs gave 0.89–1.31x with no trend, and MFEM's RAP is the same three calls rather than a fused kernel, so this is not counted as a gain until it is repeated |

The 2026-11-12 overnight run of these experiments linked the MFEM without LAPACK by mistake (it is not what this
benchmark measures); its files, `results/2026-11-12_10*.txt`, are kept but are not the results above.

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
