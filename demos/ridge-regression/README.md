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

`results/2026-09-30.txt`, medians of 5, single-threaded OpenBLAS:

| n | forming G | LU solve | Cholesky (tessera) | solve speedup | whole program |
|---|---|---|---|---|---|
| 500 | 0.0045 s | 0.0029 s | 0.0020 s | 1.43x | 1.14x |
| 1000 | 0.0336 s | 0.0180 s | 0.0112 s | 1.61x | 1.15x |
| 2000 | 0.2481 s | 0.1157 s | 0.0691 s | 1.68x | 1.14x |

Tessera matches the hand rewrite exactly. The solve is 1.4–1.7x faster, but forming VᵀV takes 1.5–2.1x as long as
the LU solve, so the whole program gains about 1.15x.
