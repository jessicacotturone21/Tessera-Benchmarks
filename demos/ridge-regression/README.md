# Ridge regression: a fact from one library, a rule from another

```
src/gram.h          form_gram_matrix guarantees SPD:  G = VᵀV + λI, λ > 0
lapacke.h           if SPD(a), LAPACKE_dgesv (LU) -> LAPACKE_dposv (Cholesky)
src/ridge_bench.c   G = form_gram_matrix(...); LAPACKE_dgesv(..., G, ...)
```

The program has no annotation of its own. The small `gram` library states what every call returns: VᵀV is positive
semidefinite, the shift makes every eigenvalue at least λ, and the function rejects λ ≤ 0. The LU → Cholesky rule is
in OpenBLAS's `lapacke.h` (`../../annotations/openblas-lapacke.patch`). Neither library knows about the other.

| arm | how |
|---|---|
| rcbase | no annotations: LU |
| tessera | `-DTESSERA_ENABLE_ANNOTATIONS -DGRAM_ENABLE_TESSERA_ANNOTATIONS` |
| manual | `-DMANUAL_CHOLESKY`: `LAPACKE_dposv` written by hand |

```
./build.sh                 # prints which LAPACK solver each arm calls
./run.sh [runs] [n ...]    # default 5 runs, n = 500 1000 2000
```

## Results

`results/2026-11-12_042206.txt` (2026-11-12), pinned to CPU 64, medians of 5, single-threaded OpenBLAS:

| n | forming G | LU solve | Cholesky (tessera) | Cholesky (manual) | solve speedup | whole program |
|---|---|---|---|---|---|---|
| 500 | 0.0044 s | 0.0029 s | 0.0020 s | 0.0020 s | 1.44x | 1.13x |
| 1000 | 0.0337 s | 0.0185 s | 0.0111 s | 0.0111 s | 1.68x | 1.17x |
| 2000 | 0.2471 s | 0.1150 s | 0.0688 s | 0.0685 s | 1.67x | 1.15x |

Tessera matches the hand rewrite. The solve is 1.4–1.7x faster, but forming VᵀV takes 1.5–2.1x as long as the LU
solve, so the whole program gains about 1.15x.
