# LAPACK inv(A)·b → solve(A, b): headroom only

```
blas.gemv(y, lapack.getri(lapack.getrf(a)), x)  ->  lapack.gesv(a, x)
```

This is the "don't invert that matrix" anti-pattern. Forming the inverse costs about 2n³ flops (getrf ≈ 2/3 n³, then
getri ≈ 4/3 n³), against about 2/3 n³ for a direct solve, so the rewrite should approach 3x as n grows.

`src/lapack_inv_solve_simple.c` times both paths in one binary under gcc, so the headroom is measurable without
Tessera:

```
./build.sh       # gcc only -> build/lapack_inv_solve_simple_gxx
./run.sh [rounds]
```

## Results

gcc 13.3 -O2 -march=native, single-threaded OpenBLAS, ms per op (recorded in the source; a 2026-10-30 run gave
2.53–2.61x):

| n | inv + gemv | gesv | speedup |
|---|---|---|---|
| 64 | 0.0407 | 0.0184 | 2.52x |
| 128 | 0.2434 | 0.0960 | 2.59x |
| 256 | 1.5521 | 0.5932 | 2.59x |
| 512 | 9.6939 | 3.3339 | 2.79x |

## Why there is no Tessera arm

The rule needs getrf/getri/gemv operands that are "an n x n array whose extent is another argument". The annotation
language has no way to say that. With the old `:byref` marker ("one object of statically known size"), lifting
round-tripped `a` through an `alloca double` of one element, and the annotated binary segfaulted inside
`LAPACKE_dge_nancheck`. `:byref` has since been retired. The same rewrite over MFEM's DenseMatrix, a single object, is
in [../mfem-dense-matrix](../mfem-dense-matrix) (`historical/mfem_inv_solve_bench.cpp`), and it needs the new
annotation spelling there too.

`src/lapack_inv_solve_bench.c` is the fuller version: a conditioning sweep, backward error, and test matrices of exact
condition number. It and the wrapper pair `src/tessera_lapack.{c,h}` are kept for when the rule can be expressed.
