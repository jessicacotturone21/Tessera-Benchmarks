# Sollya: Tessera rewrite reconnaissance (MPFR + MPFI)

Date: 2026-09-30. Source tree: `/mnt2/jessicacotturone21/sollya` (113k lines of C). This was a read-only code review.
Nothing was built or run, so no numbers in this file are new measurements. Quoted speedups come from earlier
benchmarks (`findings/mpfr_apps.md`, `mpfr/*_bench.c`) and are marked as such.

Excluded as already done: the round-1 self-square sites (`external.c:406`, `execute.c:15969`,
`sollya-library-wrappers.c:144`, `polynomials.c:2235`, `infnorm.c:4977`); the `polynomials.c:10313-10345` pow sites,
which already use `pow_ui`; and `mul+add -> fma`, which is slower in MPFR.

**Main observation:** the richest untouched layer is Sollya's own interval wrapper, `sollya_mpfi_*` in
`mpfi-compat.c`. Taylor models, Chebyshev models and interval autodiff all go through it, and it routinely bypasses
fast paths that MPFI already provides. Annotating that layer with `tessera_op` is analogous to the MPFR annotations.

---

## Ranked summary

| # | Rewrite | Sites | Cat. | Bit-exact | Confidence |
|---|---|---|---|---|---|
| 1 | `sollya_mpfi_{mul,div}_ui` -> native `mpfi_{mul,div}_ui` / `_2ui` | about 94 (19 with a literal 2 or 32) | 3 | yes (c != 0) | High |
| 2 | `pow(x, set_ui(p,n))` -> `sollya_mpfi_pow_ulong(x,n)` | about 20 | 3 | yes | High |
| 3 | scalar `mpfr_pow(x, k)`, k a small integer -> `pow_si` / `sqr` (value guard) on the faithful-eval path | `infnorm.c:5035`, `5089`, `expression.c:6583` | 3 | yes | Medium-High |
| 4 | Remez `system_solve`: `fma -> mul; add` (the fplll rule) | `remez.c:192,196,221` | 2 | no | Medium |
| 5 | three-level nested `div(r, pow(set_ui(4), set_ui(n)))` -> `div_2ui(r, 2n)` | `chebyshevform.c:733-740` | 1 | yes | High (not hot) |
| 6 | interval `pow(2, x)` -> `mpfi_exp2`, `pow(10, x)` -> `mpfi_exp10`, `x^[0.5]` -> sqrt | `autodiff.c:280`, `taylorform.c:483-485`, `chebyshevform.c:612-614` | 3 | no (tighter enclosure) | Medium |
| 7 | skip redundant NaN/Inf checks in `sollya_mpfi_mul/add/sub` after an explicit guard | `infnorm.c:696-756` | 2 | yes | Medium-Low (needs branch facts) |
| 8 | small bit-exact cleanups (`div_ui(,32)`, `mul_ui(,2)`, `div_ui(,1)`, `x+x`, `const_log2`, ...) | about 15 | 1 | yes | High (not hot) |
| 9 | interval `sin; cos` of the same x -> `sin_cos` wrapper | `base-functions.c:1170,1175` | 3 | yes | Low-Medium (wrapper needed) |

---

## 1. `sollya_mpfi_mul_ui` / `div_ui` never use MPFI's scalar ops (category 3, High)

`mpfi-compat.c:773` and `:831`:
```c
int sollya_mpfi_div_ui(sollya_mpfi_t rop, sollya_mpfi_t op1, unsigned long op2) {
  ...
  mpfi_init2(temp,8 * sizeof(op2));  mpfi_set_ui(temp,op2);
  res = sollya_mpfi_div(rop,op1,temp); sollya_mpfi_nan_normalize_opt(rop);
  mpfi_clear(temp);
```
Each call does two limb allocations, then goes through the general `sollya_mpfi_div`/`mul`: about 10 checks (empty,
has_nan x2, has_zero, has_infinity, is_zero, is_infinity ...), then a full interval `mpfi_div`/`mpfi_mul`.
`mpfi_mul_ui`, `mpfi_div_ui`, `mpfi_mul_2ui` and `mpfi_div_2ui` are not used anywhere in Sollya.

Rules (the RHS are small user wrappers: empty check, `mpfi_*` call, `sollya_mpfi_nan_normalize`):
```
#pragma optimize "sollya_mpfi.div_ui(r, x, 2) -> sollya_mpfi_div_2ui(r, x, 1)"
#pragma optimize "sollya_mpfi.mul_ui(r, x, 2) -> sollya_mpfi_mul_2ui(r, x, 1)"
#pragma optimize "sollya_mpfi.div_ui(r, x, 32) -> sollya_mpfi_div_2ui(r, x, 5)"
#pragma optimize "if nonzero(c): sollya_mpfi.mul_ui(r, x, c) -> sollya_mpfi_mul_ui_native(r, x, c)"
#pragma optimize "if nonzero(c): sollya_mpfi.div_ui(r, x, c) -> sollya_mpfi_div_ui_native(r, x, c)"
```
Why it is bit-exact: `[c,c]` is an exact point interval, so interval mul/div by it rounds each endpoint once, RD/RU,
which is exactly what `mpfi_mul_ui`/`div_ui` do. The `_2ui` forms are exact. With c != 0 none of the wrapper's special
cases (0*inf -> NaN, x/0 -> full range) can trigger. **To verify:** the sign of zero in the `is_zero` shortcut
(`sollya_mpfi_set_ui(rop,0)` vs MPFI's result). `nonzero(c)` is literal, or loop-derived (`i+1`, `index`), or can be
runtime-guarded.

Literal-constant sites:
- `chebyshevform.c:385, 388` (`div_ui(...,2)` over the whole product array in Chebyshev-model multiplication), `:464`, `:736`
- `chebyshevformaux.c:138, 143, 204, 209, 283, 468, 555, 556, 757, 823, 870, 953, 980`
- `supnorm.c:1570` (`div_ui(...,32)`)

Hot loops:
- `getChebMatrix`, `chebyshevformaux.c:280-285`, O(n^2), recurrence T_i = 2 x T_{i-1} - T_{i-2}:
  ```c
  sollya_mpfi_mul(temp,(*chebMatrix)[(i-1)*n+j], (*chebMatrix)[n+j]);
  sollya_mpfi_mul_ui(temp,temp,2);
  sollya_mpfi_sub((*chebMatrix)[i*n+j],temp,(*chebMatrix)[(i-2)*n+j]);
  ```
- Clenshaw, `chebyshevformaux.c:978-984` (same shape, `mul_ui(zz,zz,2)` per iteration).
- `composition_AD`, `autodiff.c:145-153` (`mul_ui(.., i+1)`, `div_ui(res[i], res[i], i)`), which recurses once per
  composition depth.
- Base-function Taylor recurrences in `base-functions.c`: `1073, 1102, 1126, 1171-1227` (sin/cos/sinh/cosh
  `div_ui(res[i], res[i-2], (i-1)*i)`), `1272-1332`, `1414-1424`, `1498-1508`, `1584-1594`, `1682-1692`, `1766-1777`,
  `1850-1856`.

Honest caveat: the general-`c` case could equally be fixed inside the wrapper itself. The literal `2 -> shift`
cases are where the call-site constant matters.

Expected gain: per call, one interval mul/div (up to 4 endpoint ops for sign-mixed intervals), two allocations and
about 10 check calls become two `mpfr_mul_ui`/`div_ui`, or two exponent adjustments for `_2ui`. In `getChebMatrix`
this is one of the three ops in the inner loop. Not measured.

## 2. Integer exponent materialised as an interval, then generic `sollya_mpfi_pow` (category 3, High)

Pattern:
```c
sollya_mpfi_set_ui(pow, n);
sollya_mpfi_pow(temp, temp, pow);
```
`sollya_mpfi_pow_ulong` is public (`mpfi-compat.h:191`) but is used only in `polynomials.c:10468, 10489`.
`sollya_mpfi_pow` itself dispatches to it (`mpfi-compat.c:1446-1456`), after has_nan x2, is_empty x2, `equal_p`,
`integer_p`, `sgn` and `fits_ulong_p`.

```
#pragma optimize "sollya_mpfi.pow(r, x, sollya_mpfi.set_ui(p, n)) -> sollya_mpfi_pow_ulong(r, x, n)"
#pragma optimize "if nonneg(n): sollya_mpfi.pow(r, x, sollya_mpfi.set_si(p, n)) -> sollya_mpfi_pow_ulong(r, x, n)"
```
Sites:
- `taylorform.c:310-311, 520-523 (+527), 622-625, 745-747, 1120-1123, 1239-1242, 1374-1377` (the last uses `set_si`
  with `t->n`, the Taylor order, so n >= 0 is a domain fact)
- `taylorform.c:1008-1011, 1058, 1168, 1214`: `powx`/`pow` are set a few lines earlier. Check the dataflow window.
- `supnorm.c:722-723` (`set_si(nAsInterval, n)`)
- `chebyshevform.c:733-734`
- `chebyshevformaux.c:395-396` (inside a loop over i)
- `base-functions.c:1428-1429, 1512-1513, 1598-1599, 1696-1697, 1781-1782`

Bit-exact because it takes the same path the wrapper already takes. The gain is the checks plus the `set_ui`: modest
per call.

## 3. Scalar `mpfr_pow` with a small integer exponent on the faithful-evaluation path (category 3, value guard, Medium-High)

`infnorm.c:5033-5037` (`__tryFaithEvaluationOptimizedPow`, the VARIABLE^CONSTANT case):
```c
ternary = mpfr_pow(y, x, *(accessThruMemRef(h)->value), GMP_RNDN);
```
Also `infnorm.c:5089` (both sub-results exact) and `expression.c:6583` (`evaluate`, POW case).

Why it is hot: Remez builds its monomials as `makePow(makeVariable(), makeConstantInt(i))` (`remez.c:307, 2815,
2845`). The error polynomial is `constructPolynomial` (`remez.c:306-308`), which also produces POW nodes, and its
Horner conversion is commented out (`remez.c:~2129-2134`). So `remezMatrix` (`remez.c:2027`), `single_step_remez`
(`remez.c:1084, 1117`) and `qualityOfError` call `mpfr_pow(x, i)` repeatedly with a small integer i.

```
#pragma optimize "if integer(y) && fits_slong(y) && prec(r) <= 1024: mpfr.pow(r, x, y, rnd) -> mpfr.pow_si(r, x, mpfr_get_si(y), rnd)"
#pragma optimize "if equals(y, 2): mpfr.pow(r, x, y, rnd) -> mpfr.sqr(r, x, rnd)"
#pragma optimize "if equals(y, 0.5) && !(x == -0 || x == -inf): mpfr.pow(r, x, y, rnd) -> mpfr.sqrt(r, x, rnd)"
```
The guard is a runtime value test on the constant node. All of these are correctly rounded, so the rewrite is
bit-exact (with the sign-of-zero / -inf guard for sqrt). Earlier measurements (`findings/mpfr_apps.md` section 2.4):
pow_si is 1.5-2.9x at <=512 bits but 0.75x at 4096 for n >= 3, hence the precision guard; sqr is 1.3-49x; sqrt is
66-298x. Sollya's default working precision (165 bits) is in the favourable range.

**To verify:** whether these MEMREF trees get a `polynomialRepresentation` (`infnorm.c:6083`). If so, evaluation takes
`__sparsePolynomialEvalMpfr`, which already uses `pow_ui`, and this site is cold. `addMemRef` does not appear to attach
one eagerly (it is set in horner/canonical/derivative/compose paths, `expression.c:9179`, `9346`, ...), but a profile
should confirm this.

The earlier round said "Sollya pow sites already use pow_ui". That covered `polynomials.c` only. This
`infnorm.c`/`expression.c` path was not checked.

## 4. Remez `system_solve`: `fma -> mul; add` (category 2, Medium, not bit-exact)

`remez.c:185-196, 221` is Gaussian elimination with full pivoting, O(n^3) `mpfr_fma` calls:
```c
mpfr_div(lambda, M[coeff(i,j0,n)], M[coeff(i0,j0,n)], GMP_RNDN);
mpfr_neg(lambda, lambda, GMP_RNDN);
...
mpfr_fma(M[coeff(i,j,n)], lambda, M[coeff(i0,j,n)], M[coeff(i,j,n)], GMP_RNDN);
```
```
#pragma optimize "if tolerates_two_roundings(M): mpfr.fma(d, b, c, d, rnd) -> mpfr.mul(t, b, c, rnd); mpfr.add(d, d, t, rnd)"
#pragma optimize "if tolerates_two_roundings(M): mpfr.fma(d, mpfr.neg(l, l, r0), c, d, rnd) -> mpfr.mul(t, l, c, rnd); mpfr.sub(d, d, t, rnd)"
```
The fact: Remez is self-correcting. It re-evaluates the error and iterates, and the interpolation solve only needs
the standard rounding model, so two roundings are acceptable. This is method knowledge and must be declared. It is
the same rule as the fplll finding (1.26x at 128 bits, 1.12x at 212 bits on the fma kernel). End to end the gain is
probably small, since n <= about 20 and the cost is dominated by function evaluation. Remez already times this
phase ("Remez: solving the system", `pushTimeCounter`), which gives the fraction directly.

The same shape appears in `remez.c:1931, 1987, 2682` (Chebyshev nodes, O(n), cold).

## 5. Nested three-level rule (category 1, High, not hot; good demo)

`chebyshevform.c:733-740`:
```c
sollya_mpfi_set_ui(pow, n);
...
sollya_mpfi_mul_ui(tt->rem_bound,tt->rem_bound,2);
sollya_mpfi_set_ui(temp, 4);
sollya_mpfi_pow(temp, temp, pow);
sollya_mpfi_div(tt->rem_bound,tt->rem_bound,temp);
```
```
#pragma optimize "sollya_mpfi.div(r, r, sollya_mpfi.pow(t, sollya_mpfi.set_ui(t, 4), sollya_mpfi.set_ui(p, n))) -> sollya_mpfi_div_2ui(r, r, 2*n)"
```
Combined with rule 1 on line 736, the whole sequence becomes `div_2si(r, 2n-1)`. It is bit-exact because 4^n is a
power of two, so it is always exact and dividing by it is exact.

## 6. Interval `CONSTANT^x` through log/mul/exp (category 3, value guard, Medium, not bit-exact)

The non-integer branch of `sollya_mpfi_pow` (`mpfi-compat.c:1532-1537`) runs `sollya_mpfi_log`, `sollya_mpfi_mul`
and `sollya_mpfi_exp` at prec+66 bits. Sites where the base is a constant:
- `autodiff.c:278-280` (`powerFunction_diff`, the AD of p^x)
- `taylorform.c:482-485`
- `chebyshevform.c:612-614`

```
#pragma optimize "if equals(p, 2): sollya_mpfi.pow(r, sollya_mpfi.set_fr(t, p), x) -> mpfi_exp2(r, x)"
#pragma optimize "if equals(p, 10): sollya_mpfi.pow(r, sollya_mpfi.set_fr(t, p), x) -> mpfi_exp10(r, x)"
```
Sollya has no `exp2` builtin, so users write `2^x`. The result is a tighter enclosure, which is still valid but not
bit-identical. The scalar `pow(2,x) -> exp2` was 1.0x in MPFR, but here three interval ops at +66 bits collapse into
one, so a gain is expected. Unmeasured. The analogous `x^[0.5,0.5] -> sollya_mpfi_sqrt` needs its semantics checked
when x contains negative numbers.

## 7. Redundant defensive checks after an explicit guard (category 2, Medium-Low)

`infnorm.c:696-721` (and the `731-756` non-reused branch) in `evaluateIRec`:
```c
if (sollya_mpfi_has_nan(reusedVars[0]) || sollya_mpfi_has_infinity(reusedVars[0]) ||
    sollya_mpfi_has_nan(reusedVars[1]) || sollya_mpfi_has_infinity(reusedVars[1])) { ... }
else { switch ... sollya_mpfi_mul(result, reusedVars[0], reusedVars[1]); ... }
```
`sollya_mpfi_mul` (`mpfi-compat.c:666-703`) then re-tests empty, NaN, infinity and zero.
```
#pragma optimize "if bounded(a) && bounded(b): sollya_mpfi.mul(r, a, b) -> mpfi_mul(r, a, b)"
#pragma optimize "if bounded(a) && bounded(b): sollya_mpfi.add(r, a, b) -> mpfi_add(r, a, b)"
```
The fact comes from the enclosing `if`. **This requires Tessera to derive facts from branch conditions**, which is not
in the current feature list. It is the core interval evaluator of infnorm, so it is hot, but the saving is roughly
10 cheap non-inlined calls against an `mpfi_mul` at about 165 bits.

## 8. Small bit-exact cleanups (category 1, not hot)

| Site | Code | Rewrite |
|---|---|---|
| `supnorm.c:1340, 1410, 1541` | `mpfr_div_ui(x,x,32,...) /* exact, 32 is a power of 2 */` | `div_2ui(x,x,5)`. The author knew it. |
| `supnorm.c:1320, 1513` | `div_ui(gamma,accuracy,32)` | `div_2ui(...,5)` |
| `supnorm.c:1359, 1640` | `div_ui(bound,accuracy,2)` | `div_2ui(...,1)` |
| `infnorm.c:3149, 4183` | `mpfr_mul_ui(yb,yb,2)` | `mul_2ui(yb,yb,1)` |
| `infnorm.c:295` | `mpfr_div_ui(x,x,1)` | removed (identity) |
| `infnorm.c:4741` | `mpfr_add(y,x,x)` (VARIABLE+VARIABLE) | `mul_2ui(y,x,1)` |
| `infnorm.c:4739` | `mpfr_sub(y,x,x)` | `if number_p(x)`: `set_ui(y,0)` |
| `base-functions.c:1140` | `set_ui(t,2); sollya_mpfi_log(t,t)` | `mpfi_const_log2(t)` (cached, same [RD,RU]) |
| `sturm.c:495-496` | `set_ui(aux,i); sollya_mpfi_mul(d,p[i],aux)` | `mul_ui`, then rule 1 |
| `fpminimax.c:287-289` | `set_ui(temp,2i-1); mpfr_mul(temp,temp,pi)` | `mul_ui(temp,pi,2i-1)` (needs prec >= bitlen) |
| `plot.c:483-484` | `set_si(x,i); mpfr_mul(x,x,step)` | `mul_si(x,step,i)` |

## 9. Interval sin and cos of the same argument (category 3, needs a wrapper)

`base-functions.c:1170, 1175` (`sin_diff`, and the same in `cos_diff`): `sollya_mpfi_sin(res[0], x)` and
`sollya_mpfi_cos(res[1], x)`. MPFI has no `sin_cos`, so the RHS is an expert-written `sollya_mpfi_sin_cos` that
reuses MPFI's monotonicity analysis and uses `mpfr_sin_cos` on the endpoints (scalar sin_cos measured at 1.28-1.97x).
It runs once per sin/cos node in Taylor AD. `sinh_diff`/`cosh_diff` are analogous, but `sinh_cosh` needs the
`EXP(x) >= 0` guard.

Also (low): `fpminimax.c:110-122` `mpq_cmpabs` deep-copies two rationals per comparison, inside the O(n^3) pivot search
of `exact_system_solve` (`fpminimax.c:180`). An in-place sign flip would avoid the copies. This is Sollya's own
helper, so it is really a source fix.

---

## Dead ends

- **`mul+add -> fma`:** Horner sites `polynomials.c:10313-10332`, `integral.c:222`, `plot.c:484`, `infnorm.c:2895...`.
  fma is slower in MPFR (`mpfr/mpfr_fma_bench.c`: 0.73x at 53 bits).
- **Interval Horner** (`sturm.c:506-509`, `hooks.c:1215-1220`, `autodiff.c:317-318`): MPFI has no fma.
- **Scalar `pow(2,x) -> exp2`** at `infnorm.c:5029`: measured 1.0x earlier.
- **`mpz_ui_pow_ui(zeta, 2, b+5)`** at `polynomials.c:9407`: GMP very likely special-cases a power-of-two base already.
  I did not check GMP's source.
- **Decimal parsing** at `expression.c:1228-1275`: already splits 10^k into 5^k and a shift by hand.
- **`log2_diff`/`log10_diff`** (`base-functions.c:1142, 1159`): replacing the per-coefficient division by `log(2)` with
  multiplication by a reciprocal would widen the enclosure. Not worth it.
- **Out of reach:** incremental a^i in `chebyshevformaux.c:395` (loop restructuring); reusing `(x-x0)^n` across
  taylorform functions (cross-function CSE); swapping `exact_system_solve` for FLINT's `fmpq_mat_solve` (dependency
  substitution).
- **SUB_SGN** (`infnorm.c:242, 3680, 5771`): rejected in round 2, because the difference is used afterwards.

## Benchmarkability

- Sollya is **not built** locally. **MPFI and fplll are not installed** (no library under `/usr/lib/x86_64-linux-gnu`
  and no header under `/usr/include`). MPFI is a small autotools build. fplll is optional (`--with-fplll`) and only
  needed for fpminimax.
- Built-in drivers:
  - `tests-tool/timecheck.sollya` is a timing-regression script: `remez(exp(x),15,[-1b-1;1b-1])`,
    `remez(1,[|1,...,15|],...,1/sin(x))`, several `dirtyinfnorm`, `horner`, `evaluate`, all normalised by a
    `nop` yardstick.
  - `tests-lib/tremez.c`, `tdirtyinfnorm.c`, `tcheckinfnorm.c`, `tfpminimax.c` are C drivers against libsollya.
  - supnorm, taylorform and chebyshevform can be driven from `.sollya` scripts.
- The cheapest path is standalone kernel microbenchmarks in the style of `mpfr/*_bench.c`: `getChebMatrix` and
  Clenshaw (rules 1 and 2), `composition_AD` and `multiplication_AD` (rule 1), `system_solve` (rule 4), and a POW-node
  evaluation loop (rule 3). This avoids compiling all 113k lines through reactant-clang. The end-to-end candidate is
  `timecheck.sollya` tests #0/#1 (remez) for rule 3, once the `polynomialRepresentation` question is settled.
