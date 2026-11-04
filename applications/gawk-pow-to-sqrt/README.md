# gawk -M: x^0.5 becomes sqrt, under a value guard

With `-M`, gawk does arithmetic in MPFR, and `x^y` is `mpfr_pow` (gawk's `mpfr.c`). When y is 0.5 at run time, `mpfr_sqrt` gives
the same correctly rounded result, much faster. The rule is in MPFR's header (`../../annotations/mpfr.patch`):

```
if mpfr.nan_p(y) == 0 && mpfr.cmp_d(y, 0.5) == 0 && mpfr.signbit(x) == 0,
   mpfr.pow(rop, x, y, rnd) -> mpfr.sqrt(rop, x, rnd)
```

Nothing has to be declared: the condition is checked at run time, and the result is bit-identical when it holds. The
signbit test excludes −0 and negative x, where pow and sqrt differ.

gawk 5.3.2 is built from `$GAWK_DIR`. Only `mpfr.c`, the one file that calls `mpfr_pow`, goes through reactant-clang
(rcbase, or tessera with `-DMPFR_ENABLE_TESSERA_ANNOTATIONS`). Every other file is built once with clang and shared by
both arms. Both link the same gcc-built `libmpfr.a`.

```
./build.sh
./run.sh [runs] [prec ...]     # default 5 runs, PREC = 53 256 1024
```

Two workloads of 200k terms each: `half` (`s += i^0.5`, where the guard holds) and `quarter` (`s += i^0.25`, where the
guard fails, so it measures the check's cost). `run.sh` first checks that the outputs are identical.

## Results

`results/2026-09-30.txt`, wall time of the whole gawk run, medians of 5:

| PREC | half: rcbase → tessera | speedup | quarter (guard fails) |
|---|---|---|---|
| 53 | 0.35 s → 0.05 s | 7.0x | 0.97x |
| 256 | 0.91 s → 0.08 s | 11.4x | 0.99x |
| 1024 | 3.15 s → 0.12 s | 26x | 1.00x |

The awk program is a loop written to exercise `^`. The speedup is for the whole process, but the workload is chosen
to be dominated by the rewritten call.
