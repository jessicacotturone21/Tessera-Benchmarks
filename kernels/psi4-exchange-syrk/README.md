# Psi4's exchange build: a product of a matrix with its own transpose → dsyrk

```
src/psi4_tessera.h   C_DGEMM is the op blas.gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
                     if a == b && transa == 'N' && transb == 'T' && lda == ldb && m == n, -> tl.gemm_aat(...)
src/psi4_kbuild.c    if (lr_symmetric) T2 = T1; ...; C_DGEMM('N', 'T', nbf, nbf, k, 1.0, T1, ..., T2, ..., 1.0, K, nbf)
```

`src/psi4_kbuild.c` reproduces Psi4's density-fitted exchange build, `DFHelper::compute_K`
(`psi4/src/psi4/lib3index/dfhelper.cc:3346-3372`, Psi4 `64fc540`), with Psi4's row-major `C_DGEMM` wrapper in
`src/c_dgemm.c`; Psi4 itself is too large to build here. For a symmetric density Psi4 sets `T2 = T1` and then
computes K += T1 T1ᵀ with a general `dgemm`. `dsyrk` computes the same symmetric product with half the
multiplications.

The rule fires where both operands are the same matrix with the same leading dimension. Psi4 sets the alias on a
branch, so Tessera checks `a == b` at run time. The helper `tl_gemm_aat` calls `dsyrk` into a scratch buffer and
adds it to every element of C with `alpha` and `beta`, so C is not assumed symmetric and the result is `gemm`'s.

| arm | how |
|---|---|
| gxx | gcc, as written |
| rcbase | reactant-clang and the Tessera passes, no annotations (the control) |
| tessera | the same with `-DPSI4_TESSERA` |
| manual | the same pipeline, `dsyrk` called by hand (`-DMANUAL`) |

```
./build.sh                 # prints the calls compute_K makes in each arm
./run.sh                   # 1 BLAS thread; THREADS="1 8" also runs 8 threads (idle cores only)
OPENBLAS_LIB=scipy_openblas ./build.sh   # against a scipy-openblas wheel's library
```

## Results (2026-11-10, results/2026-11-10.txt)

One BLAS thread, best of 3. "K product" is the `C_DGEMM` the rule rewrites; "total" also includes the two
transforms that form T1 (and T2).

| nbf | k = nocc · block | density | K product rcbase → tessera (s) | speedup | total speedup |
|---|---|---|---|---|---|
| 500 | 5,000 | symmetric | 0.198 → 0.112 | 1.77x | 1.15x |
| 1000 | 10,000 | symmetric | 0.705 → 0.392 | 1.80x | 1.16x |
| 2000 | 10,000 | symmetric | 1.330 → 0.710 | 1.87x | 1.20x |
| 500 / 1000 / 2000 | | non-symmetric (control) | unchanged | 0.99–1.01x | 1.00–1.02x |

- tessera matches manual within 2%. K differs from rcbase's by at most 1.2e-10 on entries up to 1.5e5 (dsyrk sums
  in a different order); the control's K is bit-identical.
- `results/2026-11-10.interrupted.txt` has an earlier run whose 8-thread part ran on busy cores and is not usable.
  In an earlier, quieter test the K product at 8 threads was 0.89–0.95x: with OpenBLAS, multithreaded `dsyrk` did
  not beat `dgemm` at these sizes, so the rule as written pays off single-threaded only.

## Caveats

- A reproduction, not Psi4: no Schwarz screening, one density, the same (Q|mn) block for every auxiliary block.
- The whole exchange step gains 1.15–1.20x because the transforms that form T1 are not rewritten.
