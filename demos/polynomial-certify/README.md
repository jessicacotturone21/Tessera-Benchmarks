# Fit and certify a polynomial: three libraries' rules, no gain end to end

A small version of what Sollya's supnorm does: fit p ≈ atan on [0, 1] with Chebyshev polynomials, then bound the error.

1. **LAPACK:** least squares through the normal equations. `gram.h` (shared with
   [../ridge-regression](../ridge-regression)) guarantees the Gram matrix is SPD, so the rule solves by Cholesky.
2. **MPFR:** the largest |f − p| over S points in 128-bit arithmetic, an estimate of the error from below.
3. **MPFI:** a proven upper bound, by the mean-value form on M subintervals.

Steps 2 and 3 multiply and divide by literal powers of two throughout. The rules in `mpfr.h` and `mpfi.h` turn those
into exponent shifts: `if constant(n) && power_of_two(n), mul_ui/div_ui -> mul_2ui/div_2ui`. For MPFR, its own macros
already do this. For MPFI, nothing does.

| arm | how |
|---|---|
| macro | MPFR's macros on, as code is built today, no rules |
| rcbase | `-DMPFR_USE_NO_MACRO`, no rules |
| tessera | `-DMPFR_USE_NO_MACRO` and every library's annotations |

```
./build.sh            # prints the LAPACK/MPFR/MPFI calls each arm makes
./run.sh [runs] [d K S M]
```

## Results

`results/2026-10-01.txt` holds **one** run (degree 10, K = 4000, S = 20000, M = 16384):

| phase | macro | rcbase | tessera |
|---|---|---|---|
| fit (LAPACK) | 0.44 ms | 0.42 ms | 0.40 ms |
| MPFR estimate | 108.8 ms | 108.8 ms | 108.0 ms |
| MPFI bound | 128.9 ms | 129.5 ms | 130.2 ms |

Nothing changes end to end. The power-of-two operations are a negligible part of the work, and the fit is under a
millisecond. The rewrites do fire: `build.sh` shows dposv and the `_2ui` calls in the tessera arm. The error estimate
and bound move in the 7th digit (5.9028312871e-09 → 5.9028306422e-09), because Cholesky rounds differently from LU in
the fit.

Kept as the negative result for overhead-only rewrites in a real computation. A run of 5 has not been done.
