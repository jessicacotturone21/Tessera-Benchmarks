# MPFR in real applications: fast-path rewrites beyond sqr and shift (round 2)

Scope: C/C++ call sites in applications that use MPFR (plus MPC/MPFI and the C++ wrappers mpreal, Boost mpfr_float, kv,
fplll FP_NR, and gmpfrxx in MPLAPACK), and the fast paths that MPFR already ships. Round 1 already covered self-multiply to sqr,
division by 2^k to shift, and mul+add to fma (which was slower). Nothing under /mnt2 was modified. All clones and builds are
under `scratchpad/clones` and `scratchpad/apps_bench`.

Artifacts (all in `scratchpad/apps_bench/`):
- `mpfr_rewrite_micro.c` covers 32 rewrites at 53/128/512/4096 bits, with a bit-exactness check on 4000 inputs. Results are in
  `micro_local.txt` (MPFR 4.3.0-dev, local clone) and `micro_sys.txt` (Debian MPFR 4.2.1). The two agree to within noise.
- `mpfr_rewrite_micro2.c` covers the fplll-, mpreal- and pow-motivated rewrites (`micro2_local.txt`). `micro3.c` covers
  pow(x,-0.5) and rootn (`micro3.txt`). `micro4.c` covers sin_cos and sinh_cosh as a function of |x| (`micro4.txt`, `micro4b.txt`).
- `scan_mpfr.py` is a heuristic scanner for adjacent-call patterns in C/C++ trees.
- End-to-end measurements: `gawk_build/` (gawk -M), `fplll_build/` (fplll LLL), `bagel_rys/` (BAGEL rysroot_gmp).

Machine: AMD Threadripper PRO 7995WX, runs pinned with taskset, best of 5.

---

## 1. Ranked summary (value x benchmarkability)

| # | Application / site | Rewrite | Category | Measured | Bit-exact? | Driver |
|---|---|---|---|---|---|---|
| 1 | **GNU gawk -M** `mpfr.c:1483` (`mpg_pow`) | `mpfr_pow(r,x,y)` with y==0.5 at runtime -> `mpfr_sqrt` (value-guarded) | 3 | **awk script `s+=i^0.5`: 7.0x (PREC=53), 11x (256), 24x (1024) end-to-end** | yes (guard excludes x=-0, -inf) | gawk builds in about 1 min; an awk one-liner is the driver |
| 2 | **fplll** `nr/nr_FP_mpfr.inl:189-198` (addmul = `mpfr_fma`), used by `gso.h:326` heuristic Gram | `fma(d,b,c,d)` -> `mul;add` (reverse of round-1 rule) | 2 | **`fplll -a lll -f mpfr -m heuristic`, knapsack dim 120: 1.26x at p=128, 1.12x at p=212; output basis byte-identical**. proved mode unchanged. | no: per-op rounding differs, final output identical | autotools build about 2 min; `latticegen` plus the CLI |
| 3 | **BAGEL** Rys root generator `rys/interpolate/rys_gmp.cc:53-55` | loop-invariant pure call `exp(-T)` hoisted out of a 149-iteration loop (mpreal) | 1 (pure-call LICM) | **rysroot_gmp at 2048 bits: 8.5x (nroot=1), 3.1x (7), 1.8x (13), 1.27x (25), 1.10x (40); results bit-identical** | yes | standalone file plus mpreal plus gsl; driver in `bagel_rys/driver.cc` |
| 4 | mpreal / kv / Boost wrappers: `pow(x, 0.5)`, `pow(x, 2.0)`, `pow(x,-0.5)`, `pow(x, (long long)n)` all reach `mpfr_set_d`+`mpfr_pow` | `pow(x, set_d(t,0.5))` -> sqrt; `set_d(t,2.0)` -> sqr; `set_d(t,-0.5)` -> rec_sqrt; integer -> pow_si | 3 | micro: 0.5 -> sqrt **66-298x**; -0.5 -> rec_sqrt **19-37x**; 2.0 -> sqr **1.3-49x**; n -> pow_si **2-2.5x at <=128 bits but 0.75x at 4096 for n>=3** | yes (sign-of-zero/-inf guard) | header-level; every mpreal/kv user. See 2.4. |
| 5 | sin+cos of the same argument: Qalculate `Number.cc:9154-9159` (+3 copies), gmpy2 `gmpy2_mpc_misc.c:288-291`, TIDES (TOMS 924) `mpfrITER.c:729-730`, SLEEF testers, CHarm `gfm_cap_q_ddist.c:77-78`, AMUSE-sandbox kepler.c, MPC `exp.c:75-76` | `sin(s,x,r); cos(c,x,r)` -> `sin_cos(s,c,x,r)` | 3 (TIDES: its own `mpfrts_sin_cos` wrapper exists but is unused) | micro **1.28-1.97x**, never slower | yes (only when both rounding modes are equal) | none of these sites is hot in its app. See 2.5. |
| 6 | sinh+cosh of the same argument (TIDES `mpfrITER.c:803-804`, SLEEF testers, AMUSE-sandbox kepler.c:37-38, giac) | `sinh;cosh` -> `sinh_cosh`, **only if EXP(x) >= 0** | 3 | 1.1-2.0x for abs(x) >= 0.5; **0.44-0.9x for abs(x) < 0.5, and 300x slower for tiny x** | yes | runtime guard `mpfr_get_exp(x) >= 0` is mandatory |
| 7 | MPLAPACK examples `Hilbert_inverse_mpfr.cpp:76-77`, `Pascal_inverse_mpfr.cpp:72-79`, `Hilbert_linear_solve_mpfr.cpp:78` | `if SPD(A)`: getrf+getri -> potrf+potri+symmetrize; gesv -> posv | 2 | not built (needs gmpfrxx_mkII download and a very large build). Flop count 2n^3 -> n^3, and flops dominate under MPFR, so expect about 2x on the factorization. | no (different algorithm, same accuracy class) | build is heavy. The examples are toys (n <= 49). |
| 8 | Division by an integer-valued mpfr_t: BAGEL DAWSON branch `rys_gmp.cc:76`, MPLAPACK `Hilbert_*:61/67` (`one / mtmp`) | `div(r,x,set_si(k,n))` -> `div_si`; or runtime-guard `mpfr_integer_p(k)&&fits_slong` | 1/3 | micro **8.3x at 4096, 2.6x at 512, 1.4x at 128**, ~1x at 53 | yes (needs prec(k) >= bitlen(n)) | small share of runtime in both apps |
| 9 | SLEEF `gencoef.c:210-213, 245-249, 314-318` | `pow(x, set_d(t,(double)j*PMUL+PADD))` -> `pow_si(x, j*PMUL+PADD)` | 1 | micro: 2-2.5x at <=212 bits, **slower (0.75-0.85x) at 4096**, which is PREC in phase 1 | yes | runnable offline tool, **but phase 2 has a use-after-free** (see section 4) |
| 10 | log(x)/log(2) with log(2) recomputed | -> `mpfr_log2` | 3 | 1.7-2.0x (none if log2 came from `const_log2`, which is cached) | no (log2 is correctly rounded; the original rounds twice) | no hot app site found |

Measured but not a speed win (report as accuracy rewrites or negative results):
- `sqrt(sqr a + sqr b)` -> hypot: 0.2-0.9x.
- `a*b+c*d` -> fmma: 0.64-0.95x.
- `sqrt;ui_div(1,.)` -> rec_sqrt: 0.45-1.09x.
- `log/log(10)` -> log10: ~0.8-1.0x (MPFR's log10 is itself log/log(10)).
- `exp-1` -> expm1: 0.8-1.0x. `log(1+x)` -> log1p: 1.0-1.3x.
- `pow(2,x)` -> exp2 and `pow(10,x)` -> exp10: 1.0x.
- `sin/cos` -> tan: 0.85-1.0x. `atan(y/x)` -> atan2: 0.9-1.0x. `exp(y log x)` -> pow: 0.9x.
- `set_ui 1; div` -> `ui_div`: 0.55-1.0x. `set_ui; sqrt` -> `sqrt_ui`: ~1x. `1/exp(x)` -> `exp(-x)`: ~1.05x. `rootn_ui(x,3)` -> cbrt: 1.0x.
- `fma(x,y,z)` -> dot via `mpfr_dot`: 0.3-0.96x.

Large speedups on patterns that are rarely written in applications (keep as rules, no strong app site found):
- `sqrt(sqr x)` -> `|x|`: bit-exact under RNDN, 4-239x.
- `sub t=x-y; sgn(t)` -> `cmp(x,y)` when t is dead: 2-16x.
- `gamma(set_ui(n+1))` -> `fac_ui(n)`: 1.6-7x, bit-exact.
- `rootn_ui(x,2)` -> sqrt: 1.1-7.7x.
- `mul(x, set_d(t,0.5))` -> `div_2ui`: 2.3-12.8x. This extends the round-1 `set_ui_2exp` producer to `set_d`, `set_ui`, `set_si` and `set_str` constants.
- const_pi inside a loop -> hoisted copy: 1.0-2.25x. It is already cached, so only the copy and rounding are saved.

---

## 2. Findings in detail

### 2.1 gawk -M: `x ^ 0.5` goes through general `mpfr_pow` (category 3, High confidence, measured end-to-end)

Repo: git.savannah.gnu.org/gawk, commit 29c2d1c0be (2026-09-29). File `mpfr.c`, lines 1476-1486 (`mpg_pow`):
```c
	} else {
		r = mpg_float();
		if (is_mpg_integer(t2))
			tval = mpfr_pow_z(r->mpg_numbr, t1->mpg_numbr, t2->mpg_i, ROUND_MODE);
		else {
			mpfr_ptr p1;
			p1 = MP_FLOAT(t1);
			tval = mpfr_pow(r->mpg_numbr, p1, t2->mpg_numbr, ROUND_MODE);   // line 1483
		}
```
gawk already sends integer exponents to `pow_z` and integer multipliers to `mul_z` (lines 1444-1447). So the authors know about fast
paths, but fractional exponents always take the general exp/log path. `mpfr_pow` has no y=0.5 special case (checked in `pow.c`:
the only special path is integer y, at line 624).

Rule. The exponent is runtime data, so the rule needs a value guard:
```
#pragma optimize "mpfr.pow(rop, x, y, rnd) -> tessera_pow_fast(rop, x, y, rnd)"
/* wrapper: if (mpfr_cmp_d(y,0.5)==0 && (!mpfr_signbit(x) || mpfr_regular_p(x))) return mpfr_sqrt(rop,x,rnd);
            if (mpfr_cmp_d(y,-0.5)==0 && !(mpfr_inf_p(x) && mpfr_signbit(x)))   return mpfr_rec_sqrt(rop,x,rnd);
            return mpfr_pow(rop,x,y,rnd); */
```
Annotation: `mpfr.pow(rop:val=out, x:val=in, y:val=in, rnd)`.

Semantics. pow and sqrt are both correctly rounded, so results are identical except at x=-0 (pow gives +0, sqrt gives -0) and
x=-inf (pow gives +inf, sqrt gives NaN). The guard excludes both. For negative regular x both return NaN. The rec_sqrt case is
the same argument: both are correctly rounded, and the only divergence is at -inf. The guard costs one `mpfr_cmp_d`, about 3 ns.

Measured with a real gawk build (`gawk_build/base` against `gawk_build/guard`, where guard is the same patch applied by hand to
`mpfr.c`). Script: `BEGIN{for(i=1.5;i<=200000;i++) s+=i^0.5}`. Output is byte-identical to 30 digits in every case.

| PREC | base `i^0.5` | guarded `i^0.5` | speedup | `sqrt(i)` reference |
|---|---|---|---|---|
| 53 | 0.42 s | 0.06 s | 7.0x | 0.05 s |
| 256 | 0.99 s | 0.09 s | 11x | 0.08 s |
| 1024 | 3.10 s | 0.13 s | 24x | 0.12 s |

Benchmarkability: excellent. `./configure && make -C support && make gawk` takes about a minute and links the system libmpfr.
The rewrite site is in one TU (`mpfr.c`). Caveat: the win depends on the awk program actually using `^0.5`, `^(1/2)`, `**0.5` or
`^-0.5`. These are common in awk one-liners (stddev, norms), but `sqrt()` is also available to users.

### 2.2 fplll: `addmul` is `mpfr_fma`, and fma is slower than mul+add at low precision (category 2, Medium, measured end-to-end)

Repo: github.com/fplll/fplll, commit 2fcdeea57e (409 stars). `fplll/nr/nr_FP_mpfr.inl:189-198`:
```cpp
inline void FP_NR<mpfr_t>::addmul(const FP_NR<mpfr_t> &b, const FP_NR<mpfr_t> &c, mp_rnd_t rnd)
{  mpfr_fma(data, b.data, c.data, data, rnd); }
inline void FP_NR<mpfr_t>::submul(...)
{  mpfr_fms(data, b.data, c.data, data, rnd);  mpfr_neg(data, data, GMP_RNDN);  // Exact }
```
Hot use: `nr/numvect.h:386-395` `dot_product` calls `result.addmul(v1[i], v2[i])` in a loop. It is called from `gso.h:326`
(`bf[i].dot_product(gf(i,j), bf[j], n_known_cols)`), which builds the approximate Gram matrix in heuristic and fast modes.

Rule (reverse of round 1):
```
#pragma optimize "if tolerates_two_roundings(d): mpfr.fma(d, b, c, d, rnd) -> mpfr.mul(t, b, c, rnd); mpfr.add(d, d, t, rnd)"
```
Fact and why it holds: the L² / heuristic-LLL error analysis (Nguyen-Stehlé) assumes only the standard floating-point model for
each operation. A dot product computed with separate roundings satisfies the same bound as a fused one. This is method knowledge
and cannot be runtime-guarded, so it must be declared: one fact on the FP type, stated by the fplll expert. The rewrite is not
bit-exact per operation.

Microbenchmark (`micro2_local.txt`):

| op | 53 | 128 | 212 | 512 | 4096 |
|---|---|---|---|---|---|
| fma -> mul+add | 1.29x | 1.56x | 0.95x | 1.08x | 1.03x |
| 64-term dot, fma loop -> mul+add loop | 1.37x | 1.91x | 1.14x | 1.03x | 1.01x |
| fma(x,x,z) -> sqr+add (squared_norm) | 1.38x | 1.25x | 1.00x | 0.98x | 1.32x |

End-to-end (`fplll_build/`). Two builds: base, and fmaoff, where addmul/submul use a thread-local temp plus mul and add/sub.
Input is `latticegen -randseed 2 r 120 400` (knapsack, dim 120, 400-bit), run as `fplll -a lll -f mpfr -p P -m M`:

| mode | p | base | rewrite | speedup | output |
|---|---|---|---|---|---|
| heuristic | 128 | 6.41-6.44 s | 5.08-5.31 s | 1.21-1.26x | identical |
| heuristic | 212 | 7.03-7.09 s | 6.26 s | 1.12x | identical |
| proved | 128/212 | 3.49/3.82 s | same | 1.00x | identical (exact integer Gram, so no FT dot products) |

Note: this is an accuracy-for-speed trade that happens to leave the final basis unchanged. It is not a classic "unused fast path".
The underlying cause (MPFR's `fma` forms the full 2n-limb product) is the same as the round-1 negative result.

### 2.3 BAGEL Rys-quadrature generator: pure `exp(-T)` recomputed 149 times per T (category 1, High, measured)

Repo: github.com/qsimulate-open/bagel, commit ad8c7c8 (124 stars). `src/integral/rys/interpolate/rys_gmp.cc:47-55`, with
`GMPPREC=2048` (`gmp_macros.h:1`):
```cpp
      const mpreal sqrtt = sqrt(T);
      ...
      fm[0] = sqrt(pi) / sqrtt * half * erf(sqrtt);
      for (int i = 1; i != 150; ++i) {
        fm[i] = halfpT * ((2*i-1) * fm[i - 1] - exp(-T));      // line 54
      }
```
The DAWSON build variant (`rys_gmp.cc:70-78`) has the same `exp(-T)` per i. It also has
`current *= mpreal(2*i+2*j-1)/mpreal(2*i+2*j+1) * T / j;`, a full-precision division of two integer-valued mpreals, which fits
rewrite #8 (`div` -> `set_si` + `div_si`).

Rule: this is not a pattern rewrite. It needs `mpfr_exp` to be declared pure (`pure_tessera_op("mpfr.exp(rop:val=out, x:val=in, rnd)")`)
so that CSE/LICM can hoist it. Through mpreal the call sequence is `init2(tmp); neg(tmp,T); exp(tmp,tmp); sub; clear(tmp)` per
iteration, so the hoist must move an init/neg/exp group and sink the clear. This is borderline with the "no loop restructuring"
rule: the loop is untouched and only an invariant pure library call moves. Mark it as such.

Measured with the real `rys_gmp.cc` (upstream mpreal.h swapped for the modern advanpix one, because the bundled 2012 mpreal no
longer compiles against MPFR >= 4.2). Base is compared with an `exp(-T)` hoist applied by hand, over 12 T points per box, at 2048
bits. Results are **bit-identical** (`bagel_rys/rys_bench.txt`):

| nroot | 1 | 3 | 7 | 13 | 25 | 40 |
|---|---|---|---|---|---|---|
| speedup | 8.51x | 6.55x | 3.15x | 1.79x | 1.27x | 1.10x |

The production generator loops nroot = 1..51 × 43 boxes × 12 points, so the overall gain is roughly 1.3-1.5x (estimate). Also in
`main.cc:115-117`, the Chebyshev DCT evaluates `mpfr::cos(pi * j * (k + half) / n)` twice with identical arguments in the inner
loop (for `sum` and `sum2`). Pure-call CSE would halve that loop.

### 2.4 Wrapper-level `pow(x, <double constant>)` (mpreal, kv, Boost): category 3, High, micro only

- mpreal.h (advanpix, b864ace), lines 3066-3069: `pow(const mpreal& a, const double b, rnd)` returns `pow(a, mpreal(b), rnd)`.
  That is `mpfr_set_d` + `mpfr_pow`, the general exp/log path. So user code `pow(x, 0.5)` or `pow(x, 2.0)` gets no fast path.
  Also lines 3025-3029: `pow(mpreal, long long)` becomes `pow(a, mpreal(b))`, general `mpfr_pow` instead of `pow_si`, even though the
  `long` overload at 3049-3054 uses `mpfr_pow_si`.
- kv (mskashi/kv, 98 stars), `kv/mpfr.hpp:462-464`: a non-integral C such as `pow(x, 0.5)` becomes `pow(x, mpfr(y))`, which is `mpfr_pow`.
- Boost.Multiprecision mpfr backend: `eval_pow` goes straight to `mpfr_pow`.
- After inlining, Tessera sees `mpfr_set_d(t, 0.5); mpfr_pow(r, x, t)` with a literal constant. Rules, with annotations
  `mpfr.set_d(rop:val=out, d, rnd)` and `mpfr.pow(rop:val=out, x:val=in, y:val=in, rnd)`:
```
#pragma optimize "mpfr.pow(rop, x, mpfr.set_d(t, 0.5, r0), rnd)  -> tessera_sqrt_signsafe(rop, x, rnd)"
#pragma optimize "mpfr.pow(rop, x, mpfr.set_d(t, -0.5, r0), rnd) -> tessera_rec_sqrt_signsafe(rop, x, rnd)"
#pragma optimize "mpfr.pow(rop, x, mpfr.set_d(t, 2.0, r0), rnd)  -> mpfr.sqr(rop, x, rnd)"
#pragma optimize "if integer(n) && prec(rop) <= 1024: mpfr.pow(rop, x, mpfr.set_si(t, n, r0), rnd) -> mpfr.pow_si(rop, x, n, rnd)"
```
  `t` must be dead after the call. Both sides are correctly rounded, so all four are bit-exact within the guards. The `_signsafe`
  wrappers keep `mpfr_pow` for x=-0 / -inf (sqrt) and x=-inf (rec_sqrt).

Micro (`micro2_local.txt`, `micro3.txt`; set_d is included in "before"):

| rewrite | 53 | 128 | 212 | 512 | 4096 |
|---|---|---|---|---|---|
| pow(x,0.5) -> guarded sqrt | 298x | 67x | 82x | 80x | 192x |
| pow(x,-0.5) -> rec_sqrt | 19x | 21x | - | 28x | 37x |
| pow(x,2.0) -> sqr | 49x | 14x | 7.4x | 4.4x | 1.3x |
| pow(x,set_si 3) -> pow_si | 2.4x | 2.3x | 2.2x | 1.6x | **0.75x** |
| pow(x,set_si 17) -> pow_si | 2.2x | 1.4x | 1.5x | 1.1x | **0.85x** |
| pow(x,set_si -2) -> pow_si | 2.9x | 2.2x | 1.8x | 1.6x | 1.06x |

`mpfr_pow_si`/`pow_ui` becomes slower than `mpfr_pow` (which routes integer y to `pow_z`, `pow.c:624-633`) at 4096 bits for n >= 3.
Hence the precision guard, and this looks like an MPFR performance issue worth noting. The in-tree application hits I found
with GitHub code search were weak: MADNESS `relops.cc` (mpreal, uses `lngamma`/`log(1+x)`), fparser's MpfrFloat, and CAPD MpInterval.
None had a verified `pow(mpreal, 0.5)` in a hot loop. The gawk case (2.1) is the confirmed instance of the same rewrite.

### 2.5 sin+cos (and sinh+cosh) on the same argument: category 3, High for correctness, Low for per-app value

Sites (all verified by reading the file):
- **Qalculate!** (libqalculate e3c97cc, 2.7k stars), `libqalculate/Number.cc:9154-9159`, and the same block at 9252-9257,
  9614-9619 and 9714-9719, in `Number::sinint()` / `cosint()` asymptotic expansions:
  ```cpp
  mpfr_set(f_cos, f_x, MPFR_RNDN);  mpfr_set(f_sin, f_x, MPFR_RNDN);
  mpfr_cos(f_cos, f_cos, MPFR_RNDN); mpfr_div(f_cos, f_cos, f_x, MPFR_RNDN);
  mpfr_sin(f_sin, f_sin, MPFR_RNDN); mpfr_div(f_sin, f_sin, f_x, MPFR_RNDN);
  ```
  Runs once per Si/Ci evaluation for large x, before a 100-term loop. Not hot.
- **gmpy2** (de3c65c, 601 stars), `src/gmpy2_mpc_misc.c:288-291` (`GMPy_Complex_Rect`): `mpfr_cos(re, phi, GET_REAL_ROUND)`,
  `mpfr_sin(im, phi, GET_IMAG_ROUND)`. The two rounding modes can differ, so a runtime guard `rnd_re == rnd_im` is needed.
  Python-level call overhead dilutes the gain to maybe 1.3x per `gmpy2.rect()` call (estimate).
- **MPC** (1916834): `src/exp.c:75-76` (purely imaginary exp), `src/sin_cos.c:200-201` and `src/eta.c:191-192`. The MPC authors
  comment "We cannot use mpfr_sin_cos since we may need two distinct rounding modes" (`sin_cos.c:202`, `eta.c:189`). This confirms
  that the rule must require equal rounding modes, and a runtime guard `MPC_RND_RE(rnd)==MPC_RND_IM(rnd)` covers the common RNDNN case.
- **TIDES** (ACM TOMS Alg. 924, CALGO repo), `libTIDES/mpfrITER.c:729-730`: `mpfrts_sin(&s[0][0], f[0][0]); mpfrts_cos(&c[0][0], f[0][0]);`.
  The same library defines `mpfrts_sin_cos` (`mpfrNUM.c:155`) and never uses it here, a textbook category 3. It runs at order 0
  only, once per integration step, which is small relative to the O(order²) recurrences. `mpfrITER.c:803-804` has the sinh/cosh
  pair; TIDES has no sinh_cosh wrapper.
- **CHarm** (blazej-bucha/charm), `src/gfm/gfm_cap_q_ddist.c:77-78`: `mpfr_cos(cospsi, psi); mpfr_sin(sinpsi, psi)`. Once per
  call, and the derivative recursion dominates.
- **AMUSE-sandbox** `marosvolgyi/kepler/kepler.c:27-29` (Stumpff functions), `37-38` (cosh/sinh) and `120-122` (Kepler iteration).
  This is a sandbox, not main AMUSE.
- **SLEEF testers** (`src/libm-tester/tester2dp.c`, `mpfr_set_default_prec(1280)` at line 93). sin at 200 and cos at 237 are on
  the same d. `mpfr_sinh` is computed twice on the same d (527 and 565), as are cosh (541/579) and tanh (553/591). That is
  pure-call CSE plus the pair rules. It is a test harness that loops until 1000 errors, so there is no fixed-work driver.
- FORM `sources/evaluate.c:577-581, 635-639`: **false positive**, these are different `case` arms of a switch.
- Boost `mpfr.hpp` and giac `gen.cc`: false positives, since these are separate one-function wrappers.

Rules:
```
#pragma optimize "mpfr.sin(s, x, rnd); mpfr.cos(c, x, rnd) -> mpfr.sin_cos(s, c, x, rnd)"          // needs a multi-root pattern
#pragma optimize "if exp_ge0(x): mpfr.sinh(s, x, rnd); mpfr.cosh(c, x, rnd) -> mpfr.sinh_cosh(s, c, x, rnd)"
```
Annotations: `mpfr.sin(rop:val=out, x:val=in, rnd)`, `mpfr.sin_cos(s:val=out, c:val=out, x:val=in, rnd)`.

Tessera capability notes:
1. These are **two-root patterns**: two independent calls with a shared input and no dataflow between them. PDL supports
   multi-root matching, but none of the existing Tessera rules use it.
2. With the in-place spelling (Qalculate: `set(c,x); cos(c,c); set(s,x); sin(s,s)`), the match must see through the `mpfr_set` copies.
3. `mpfr_sin_cos` returns a combined ternary value, `s + 4c` with 0 meaning exact, 1 meaning rounded up and 2 meaning rounded
   down. If the caller uses the individual ternary values (MPC does), the RHS needs a small decode wrapper.
4. Both rounding modes must be equal (`rnd` bound once in the pattern).

Timings (`micro4.txt` / `micro4b.txt`, local MPFR):
- sin_cos: **1.28-1.97x** for abs(x) >= 2^-40, and 1.0x for tiny x (both hit the small-argument fast path). It is never slower.
- sinh_cosh: **1.1-2.0x for abs(x) >= 2^-1**, but **0.44-0.91x for 2^-40 <= abs(x) <= 2^-4, and 50-300x slower for tiny x at
  <= 128 bits** (e.g. 53 bits, abs(x)~2^-200: 17 ns separate against 5068 ns fused). The sinh_cosh rule therefore needs the runtime
  guard `mpfr_get_exp(x) >= 0`.

**Category G evidence:** cbotx/Mandelbrot-Explorer commit d247ea66e9, "Pair generic MPFR trig operations". It replaces
`mpfr_sin`+`mpfr_cos` with `mpfr_sin_cos` in complex sin/cos/sinh/cosh (`src/engine/formula_expression_oracle.cpp`). It also adds
a `hyperbolicPair()` that uses `mpfr_sinh_cosh` only when `mpfr_get_exp(input) > -16`, "preserving the fast near-zero path". That
is exactly the guard the measurements above call for. A small repo (1 star), but a clean revert-and-re-derive demo.

### 2.6 MPLAPACK: SPD matrices passed to LU routines (category 2, Medium, not built)

Repo: github.com/nakatamaho/mplapack, commit 0daaa07d (108 stars), default MPFR precision 512 (`include/mpblas_mpfr.h:32`).
- `examples/mplapack/90_PrecisionComparison/Hilbert_inverse_mpfr.cpp:58-77`: builds a Hilbert matrix (`ainv[i+j*n] = one / mtmp`),
  which is SPD, then calls `Rgetrf(n, n, ainv, n, ipiv, info); Rgetri(n, ainv, n, ipiv, work, lwork, info);` for n=1..49.
- `Pascal_inverse_mpfr.cpp:71-79`: `a[i+j*lda] = binom(i+j, i)` is the symmetric Pascal matrix, also SPD; then `Rgetrf`/`Rgetri`.
- `Hilbert_linear_solve_mpfr.cpp:78`: `Rgesv` on Hilbert n=12.

Rules:
```
#pragma optimize "if SPD(a): mplapack.getri(n, mplapack.getrf(n,n,a,lda,ipiv,info), lda, ipiv, work, lwork, info) -> RinvSPD(n, a, lda, info)"
#pragma optimize "if SPD(a): mplapack.gesv(n, nrhs, a, lda, ipiv, b, ldb, info) -> mplapack.posv(\"U\", n, nrhs, a, lda, b, ldb, info)"
```
`RinvSPD` is `Rpotrf` + `Rpotri` + a triangle copy. The fact (a Hilbert or Pascal matrix is SPD) is mathematical and must be declared.

Expected: 2n^3 -> n^3 flops for the inverse and (2/3)n^3 -> (1/3)n^3 for the solve. MPFR ops are compute-bound, so about 2x.
Benchmarkability is poor: the build needs the external gmpfrxx_mkII download plus mpc++, the MPLAPACK tree is 616 MB, and the
examples are small and dominated by `mpfr_printf` of n^2 68-digit numbers. The same rule family as round-1 libMesh/PETSc.
Secondary site: `one / mtmp` (line 61) with `mtmp = (i+1)+(j+1)-1` integer-valued is `mpfr_div` at 512 bits, which fits
rewrite #8 (2.6x micro), but that is O(n^2) work.

### 2.7 SLEEF gencoef: pow with integer-valued exponent (category 1, Medium) plus a use-after-free bug

Repo: github.com/shibatch/sleef, commit 7623d6c (855 stars), `src/gencoef/gencoef.c` (`PREC 4096` at line 23, `PREC2 = 53*4 = 212`):
```c
      mpfr_set_d(frb, (double)j*PMUL+PADD, GMP_RNDN);   // 211, 247 (frc), 316 (frc)
      mpfr_pow(x[j][i], frd, frb, GMP_RNDN);
```
Rule: `mpfr.pow(rop, x, mpfr.set_d(t, e, r0), rnd) -> mpfr.pow_si(rop, x, (long)e, rnd)` if `integer(e)`. Here e is
`(double)int*int+int`, so a compiler can prove integrality by value-range analysis without a declared fact.

However, phase 1 runs at 4096 bits, where `pow_si` is 0.75-0.85x (slower). In the phase-2 loop, `frc` is initialised at the default
PREC=4096 (lines 199-202 run after `mpfr_set_default_prec(PREC)` at 109), so the pow output is also at 4096 bits. **Net: no win
here; do not headline.**

Side finding: `gencoef.c:280-290` calls `mpfr_inits(a[i], v[i], am[i], aa[i])` and then `mpfr_clears(a[i], v[i], am[i], aa[i])`
**inside the same loop iteration**. Phase 2 (lines 307-318) then reads `a[i]` and `v[i]`, which is a use-after-free that makes
phase-2 results garbage. Not reported upstream (research only).

---

## 3. Rules in Tessera form (new this round)

Annotations use `val=in/out/inout`. For example:
- `__attribute__((tessera_op("mpfr.sin_cos(s:val=out, c:val=out, x:val=in, rnd)")))`
- `pure_tessera_op("mpfr.exp(rop:val=out, x:val=in, rnd)")`

| rule | guard / fact | exact? | best measured |
|---|---|---|---|
| `mpfr.pow(r,x,mpfr.set_d(t,0.5,_),rnd) -> sqrt` (or runtime `mpfr_cmp_d(y,0.5)==0`) | x not -0/-inf (runtime) | yes | 66-298x micro; gawk 7-24x |
| `mpfr.pow(r,x,mpfr.set_d(t,-0.5,_),rnd) -> rec_sqrt` | x != -inf | yes | 19-37x |
| `mpfr.pow(r,x,mpfr.set_d(t,2.0,_),rnd) -> sqr` | none | yes | 1.3-49x |
| `mpfr.pow(r,x,mpfr.set_si/set_d(t,n),rnd) -> pow_si(r,x,n)` | n integral; prec <= ~1024 | yes | 1.5-2.9x (<=512 bits) |
| `mpfr.sin(s,x,rnd); mpfr.cos(c,x,rnd) -> sin_cos` | same rnd; multi-root | yes | 1.3-1.97x |
| `mpfr.sinh(s,x,rnd); mpfr.cosh(c,x,rnd) -> sinh_cosh` | `get_exp(x) >= 0` (runtime) | yes | 1.1-2.0x |
| `mpfr.div(r,x,mpfr.set_ui/si(k,n,_),rnd) -> div_ui/si(r,x,n)` | prec(k) >= bitlen(n) | yes | 1.3-8.4x |
| `mpfr.div(r,x,k,rnd) -> div_si(r,x,get_si(k))` | `integer_p(k) && fits_slong_p(k)` (runtime) | yes | 1.4-8.3x at >=128 bits |
| `mpfr.mul(r,x,mpfr.set_d/ui/si(t,2^k,_),rnd) -> mul_2si/div_2si` | literal is a power of 2 | yes | 2.3-12.8x |
| `mpfr.gamma(r, mpfr.set_ui(t,m,_), rnd) -> fac_ui(r, m-1)` | m >= 1 | yes | 1.6-7x |
| `mpfr.rootn_ui(r,x,2,rnd) -> sqrt` | x != -0 (rootn(-0,2)=+0) | yes | 1.1-7.7x |
| `mpfr.sqrt(r, mpfr.sqr(t,x,RNDN), RNDN) -> abs(r,x)` | RNDN, no over/underflow of x^2, t dead | yes (0/4000 mismatches) | 4-239x |
| `mpfr.sgn(mpfr.sub(t,x,y,rnd)) -> mpfr.cmp(x,y)` | t dead | yes (ignoring flags) | 2-16x |
| `mpfr.div(r, mpfr.log(t,x), mpfr.log(l, mpfr.set_ui(c,2))) -> log2` | none | no (becomes correctly rounded) | 1.7-2x |
| `mpfr.fma(d,b,c,d) -> mul; add` | declared: method tolerates 2 roundings | no | fplll 1.12-1.26x e2e |
| `if SPD(A): Rgetrf+Rgetri -> Rpotrf+Rpotri(+sym)`, `Rgesv -> Rposv` | declared SPD | no | ~2x (flop estimate) |
| pure-call LICM/CSE (`exp(-T)`, duplicate `cos(...)`) | `pure_tessera_op` | yes | BAGEL 1.1-8.5x |

Tessera features these rules need beyond round 1:
- multi-root patterns (sin/cos);
- runtime guards on MPFR values (`mpfr_cmp_d`, `mpfr_get_exp`, `mpfr_integer_p`);
- matching a literal constant inside a nested producer (`set_d(t, 0.5)`);
- "temp is dead after use" checks;
- a precision guard (`mpfr_get_prec(rop)`).

---

## 4. Side findings (not rewrites, but worth knowing)

1. **MPFR bug: `mpfr_erf` aborts on sqrt(3)** at precision >= 1024 bits. It reproduces in both Debian MPFR 4.2.1 and the local
   4.3.0-dev clone (`apps_bench/erf_probe3.c`: `mpfr_sqrt_ui(x,3); mpfr_erf(y,x)` gives
   `erf.c:246: MPFR assertion failed: !MPFR_IS_INF(tauk)`). Cause: in `mpfr_erf_0`, `y = RU(x^2)` is exactly 3, so at k=1
   `u = t/3 = 1` and `s = 1 - 1 = 0`. `EXP(s)` then becomes `MPFR_EXP_ZERO`, `sigmak` overflows, and `tauk` becomes +inf, which
   trips the `MPFR_ASSERTN` whose comment says it "should not" happen. BAGEL's generator hits this at T=3 (`erf(sqrt(T))`). Not reported.
2. **SLEEF gencoef use-after-free** (section 2.7).
3. **MPFR performance anomalies**:
   - `mpfr_pow_ui`/`pow_si` (n >= 3) is slower than `mpfr_pow` with the same integer as an mpfr_t at 4096 bits (0.75x).
   - `mpfr_sinh_cosh` is up to 300x slower than separate `sinh`+`cosh` for tiny x, and 0.44-0.9x for abs(x) < 0.5.
   - `mpfr_fma` is 0.73-0.95x of mul+add below 256 bits (also seen in round 1).
   - `mpfr_ui_div(1,x)` is 0.55x of `set_ui`+`div` at 53 bits.
4. `sqrt(RN(x^2)) == abs(x)` held on all 4000 random inputs at every precision (RNDN). It is a known property of binary
   floating point with RN, so the rule is bit-exact under RNDN.

---

## 5. Dead ends (checked and rejected)

- **GCC** `fold-const-call.cc` already uses `mpfr_sin_cos` (line 166) and `pow` goes through `do_mpfr_arg2`. **gfortran**
  `arith.cc` already uses `pow_si`/`pow_ui`/`pow_z`. Compile-time only, not hot.
- **Sollya** (gitlab inria, current): the pow sites in `polynomials.c:10313-10345` already use `pow_ui` for integer degrees, and
  the `mpfr_pow` there only handles non-integer constants. `infnorm.c`/`mpfi-compat.c` pow calls are interval-endpoint or
  expression-evaluation calls on symbolic data. The SUB_SGN hits (`infnorm.c:242`, `3680`, `5771`) use the difference afterwards,
  so the rule does not apply. The self-square cases were done in round 1.
- **Qalculate**: it already uses `mul_ui`, `div_ui`, `sqr`, `pow_z`, `ui_div`, `sqrt_ui`, `fac_ui` and `rootn_ui` widely. The
  interval `pow` (`Number.cc:4146-4195`) makes 4 RNDN plus 2 directed calls to find the extremum. Removing them needs monotonicity
  reasoning that rewrites user control flow, so it is out of reach. Gamma calls are on non-integer interval endpoints.
- **FORM** `evaluate.c`: sin/cos and sinh/cosh are in separate switch arms (false positive).
- **gmpy2** `gmpy2_math.c:837,941` already exposes `sin_cos`/`sinh_cosh`. Only `rect()` has the pair (2.5).
- **sl2cfoam-next** already uses `mpfr_sin_cos`, `pow_ui`, `pow_si`, `sqr` and `mul_z` (expert-written). Nothing to do.
- **kv**, **Boost.Multiprecision**, **mpreal**: the wrappers themselves are one-call-per-function. Only the pow-with-double
  overloads (2.4) are relevant.
- **fplll proved mode**: exact integer Gram, so the FT addmul is not hot and the speedup is 1.00x. fplll `get_si_exp`
  (`nr_FP_mpfr.inl:55-58`, `div_2si` then `get_si` then `mul_2si` round-trip) is cheap already.
- **MPC internals**: already use `mpfr_sin_cos` where rounding modes permit (`sin_cos.c:85,161`). The remaining separate calls
  are deliberate (distinct rounding modes).
- **Eigen MPRealSupport**: Eigen's `positive_real_hypot` (`MathFunctionsImpl.h:80-94`, max/min/div/sqr/add/sqrt/mul) could map
  to `mpfr_hypot`, but hypot measured slower than the naive form (0.2-0.9x), so this would be an accuracy rewrite only. Not pursued.
- **TIDES** `mpfrts_pow_t_c` (`mpfrITER.c:539`): the exponent is a string constant (`"0.5"`, `"-1.5"`, ...) evaluated once per
  step at order 0. It qualifies for the 0.5/-0.5 rules but is not hot.
- **MADNESS** `apps/dirac/relops.cc:397`: `log(1.0 + meps/mmc2)` is a log1p candidate for accuracy only (speed about 1x).
- **GMP-ECM**: no MPFR call patterns found (the scanner found nothing).
- **Gappa**: only interval endpoint ops (`interval.cpp`), nothing matching.
- **CGAL Gmpfr, Macaulay2, giac**: only one-call wrappers (`giac/src/gen.cc:15738-15810`, per-function `real_object::sin/cos`).
  giac `bf2gmp.h:474-497` is `set_ui(1); div` (ui_div rewrite, which is not faster).
- **Julia Base.MPFR**: call sites are in Julia (ccall), out of reach.
- **CRlibm / metalibm, Herbie**: MPFR only in test oracles, or Racket/Python/Sollya scripts. Out of reach or not hot.
- **calc / SpeedCrunch**: do not use MPFR (own bignum or HMath).
- **ReactOS calc `fun_mpfr.c`, pure-lang, rouziclib, KaisenAmin/c_std bigfloat**: one-call-per-function wrappers, interactive
  use only.
- **ABS-Fractal-Explorer** `frac_Multi_MPFR.cpp:106-109`: macro typos (`MPFR_SinCos` expands to `mpfr_cos` with 4 arguments).
  Unused code, dead end.
- **Arb/FLINT mpfr interop**: `arf_get_mpfr`/`set_mpfr` conversions only. FLINT self-squares were done in round 1.
- **PARI, Z3, Singular, MPSolve**: skipped (rejected last round).
