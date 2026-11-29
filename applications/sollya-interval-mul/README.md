# Sollya: guarded fast paths for interval multiplication

Sollya multiplies intervals through a wrapper, `sollya_mpfi_mul`, that handles empty, unbounded and NaN intervals
before calling MPFI. Two rules in Sollya's `mpfi-compat.h` (`../../annotations/sollya.patch`) skip the wrapper in the
two cases that are common in practice:

```
bounded, non-empty, neither zero:  sollya_mpfi.mul(rop, x, y) -> mpfi.mul(rop, x, y)
bounded, non-empty, either zero:   sollya_mpfi.mul(rop, x, y) -> mpfi.set_ui(rop, 0)
```

Anything else still calls the wrapper. The conditions are run-time guards built from MPFI's own predicates, so nothing
is declared.

Only `taylorform.c` goes through reactant-clang. It holds the Taylor-model product loop and `polynomialBoundSharp`,
where supnorm's multiplications are. (`infnorm.c` cannot: Reactant's MLIR inliner needs more than 118 GB on it.)

| arm | |
|---|---|
| clang | every file with the system clang: the ordinary build |
| rcbase | `taylorform.c` with reactant-clang, no rules |
| tessera | the same, with `-DSOLLYA_ENABLE_TESSERA_ANNOTATIONS -DMPFI_ENABLE_TESSERA_ANNOTATIONS` (MPFR's rules stay off) |

```
./build.sh
./run.sh [runs] [script ...]       # Sollya's own test scripts, tests-tool/check*.sollya
./check.sh                         # every test script, every arm, against the reference output
./check_mpfr_macro_rules.sh        # MPFR's mul_ui/div_ui-by-2^k macros replaced by rules, on supnorm.c
```

## Results

`results/2026-11-12_051216.txt` (2026-11-12), pinned to CPU 64, wall time of the whole Sollya run, medians of 5. All
outputs match the reference.

| script | exercises | rcbase → tessera | speedup |
|---|---|---|---|
| check015 | supnorm | 2.00 s → 1.83 s | 1.09x |
| check001, 005, 011, 012, 013, 019, 020, 021, 030 | evaluate, infnorm, taylor, fpminimax, remez, ... | | 1.00–1.01x |

The 2026-09-30 run gave check015 2.00 s → 1.71 s (1.17x), with rcbase the same as now. Why tessera's time rose is not
yet known; the build does not report which calls the rules rewrote, so whether some stopped firing has not been
checked.

The rule pays only where interval products are hot, which is supnorm. An earlier version of the rules (not kept) made check015
slower, 2.10 s against 1.97 s. The rules in the patch are the later version, the one measured here.

`check_mpfr_macro_rules.sh` is a separate check: it compiles `supnorm.c` with MPFR's macros (stock), without them,
and with MPFR's rules instead. It shows that the rules turn every literal power-of-two `mpfr_div_ui` into a shift, as
the macros do, and that Sollya still gives the reference output.
