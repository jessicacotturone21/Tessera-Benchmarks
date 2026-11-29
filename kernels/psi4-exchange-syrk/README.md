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

## Results (2026-11-13, results/2026-11-13_020240.txt, `THREADS="1 8"`)

Pinned to CPU 64 (8 threads: the eight cores of its chiplet, 64-71), median of 5. "K product" is the `C_DGEMM` the
rule rewrites; "total" also includes the two transforms that form T1 (and T2).

| threads | nbf | k = nocc · block | K product rcbase → tessera (s) | speedup | total rcbase → tessera (s) | total speedup |
|---|---|---|---|---|---|---|
| 1 | 500 | 5,000 | 0.140 → 0.080 | 1.74x | 0.337 → 0.277 | 1.22x |
| 1 | 1000 | 10,000 | 0.546 → 0.294 | 1.86x | 1.233 → 0.982 | 1.26x |
| 1 | 2000 | 10,000 | 1.099 → 0.582 | 1.89x | 2.473 → 1.951 | 1.27x |
| 8 | 1000 | 10,000 | 0.081 → 0.063 | 1.28x | 0.249 → 0.231 | 1.08x |
| 8 | 2000 | 10,000 | 0.164 → 0.118 | 1.38x | 0.486 → 0.441 | 1.10x |
| 1 and 8 | all | | non-symmetric (control) | 1.00x | | 1.00x |

- tessera matches manual within 1% with one thread and within 1.3% with eight; gxx matches rcbase within 1%. K differs
  from rcbase's by at most 8.7e-11 on entries up to 1.45e5 (dsyrk sums in a different order); the control's K is
  bit-identical.
- **Eight threads gain too, less.** The earlier note (an 8-thread test on the 2026-11-10 VM gave 0.89-0.95x for the
  product) does not hold on this machine.
- The 1-thread numbers agree with the 2026-11-12 run (`results/2026-11-12_044747.txt`: 1.73-1.89x, 1.21-1.26x).

## Caveats

- A reproduction, not Psi4: no Schwarz screening, one density, the same (Q|mn) block for every auxiliary block.
- The whole exchange step gains 1.21–1.26x because the transforms that form T1 are not rewritten.
