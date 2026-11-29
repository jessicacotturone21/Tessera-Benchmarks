# Three libraries' rules in one program

`src/interop_bench.c` runs three steps:

1. solves a 2D Poisson problem with PETSc (5-point finite differences);
2. fits a Chebyshev surrogate to the solution by ridge regression with LAPACK;
3. measures the surrogate's misfit by Simpson's rule in 256-bit MPFR. Each library's rule comes from its own header, and the facts come from a small library, `src/lib.h`:

| library | rule (header) | fact |
|---|---|---|
| PETSc | `if SPD(A)`, KSPSetOperators → + MAT_SPD, KSPCG (`petscksp.h`) | `lib.h`: `assemble_laplacian` guarantees SPD(A) |
| LAPACK | `if SPD(a)`, LAPACKE_dgesv → LAPACKE_dposv (`lapacke.h`) | `lib.h`: `form_gram_matrix` guarantees SPD |
| MPFR | `if constant(n) && power_of_two(n)`, mpfr_mul_ui → mpfr_mul_2ui (`mpfr.h`) | the literal multipliers 4, 8, 16 |

| arm | how (both with `-DMPFR_USE_NO_MACRO`) |
|---|---|
| rcbase | no annotations |
| tessera | `-DLIB_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS -DMPFR_ENABLE_TESSERA_ANNOTATIONS` (PETSc's rule is always on and needs only the fact) |

```
./build.sh                  # prints the rewritten calls
./run.sh [runs] [-m M -d D] # default 5 runs, -m 151 -d 24
```

## Results

`results/2026-11-12_042427.txt` (2026-11-12), pinned to CPU 64, medians of 5:

| phase | rcbase | tessera | speedup |
|---|---|---|---|
| PDE (PETSc) | 110.8 ms (GMRES+ILU, 289 its) | 37.3 ms (CG+ICC, 136 its) | 2.97x |
| Gram matrix | 52.1 ms | 52.2 ms | 1.00x |
| dense solve (LAPACK) | 1.29 ms | 1.09 ms | 1.19x |
| MPFR | 2.08 ms | 2.16 ms | 0.96x |
| **total** | **166.3 ms** | **92.8 ms** | **1.79x** |

The PDE error is the same in both arms (3.56e-5), and so is the surrogate misfit (1.87e-12 vs 1.88e-12). Almost all of
the gain is PETSc's. The MPFR shift rule is about 4% *slower* here, a small but consistent effect (also seen on
2026-10-01) that has not been investigated.
