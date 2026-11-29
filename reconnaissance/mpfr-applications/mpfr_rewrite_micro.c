/*
 * Microbenchmark for candidate MPFR call-sequence rewrites (round 2, apps).
 *
 * For each rewrite: "before" = the call sequence as found in applications,
 * "after" = the MPFR fast path. Inputs: NIN distinct full-mantissa values
 * (so no exact-result shortcut fires), cycled through. Each arm is timed
 * best-of-REPS. A separate correctness pass over NCHK inputs counts how
 * many results are not bit-identical (mpfr_equal_p + same sign of zero).
 *
 * Build: gcc -O2 mpfr_rewrite_micro.c -I<mpfr>/src <mpfr>/src/.libs/libmpfr.a
 * -lgmp -lm
 */
#include <gmp.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NIN 64
#define NCHK 4000
#define R MPFR_RNDN

typedef struct {
  mpfr_prec_t p;
  mpfr_t a, b, c, d;     /* inputs (point into arrays) */
  mpfr_t t1, t2, t3, t4; /* temporaries */
  mpfr_t r1, r2;         /* results */
  mpfr_t k;              /* integer-valued mpfr_t */
  unsigned long n;       /* matching integer */
} ctx;

static mpfr_t A[NCHK], B[NCHK], C[NCHK], D[NCHK];
static unsigned long NK[NCHK];

typedef void (*fn)(ctx *, int i);

/* copy input i into ctx (pointer-free: we just use mpfr_set into a,b,c,d
   outside the timed region?  No: we use the arrays directly via macros). */
#define XA (A[i])
#define XB (B[i])
#define XC (C[i])
#define XD (D[i])

/* ---- 1. sin + cos -> sin_cos ---- */
static void sincos_b(ctx *c, int i) {
  mpfr_sin(c->r1, XA, R);
  mpfr_cos(c->r2, XA, R);
}
static void sincos_a(ctx *c, int i) { mpfr_sin_cos(c->r1, c->r2, XA, R); }
/* ---- 2. sinh + cosh -> sinh_cosh ---- */
static void sinhcosh_b(ctx *c, int i) {
  mpfr_sinh(c->r1, XA, R);
  mpfr_cosh(c->r2, XA, R);
}
static void sinhcosh_a(ctx *c, int i) { mpfr_sinh_cosh(c->r1, c->r2, XA, R); }
/* ---- 3. 1/sqrt(x) -> rec_sqrt ---- */
static void recsqrt_b(ctx *c, int i) {
  mpfr_sqrt(c->t1, XA, R);
  mpfr_ui_div(c->r1, 1, c->t1, R);
}
static void recsqrt_a(ctx *c, int i) { mpfr_rec_sqrt(c->r1, XA, R); }
/* ---- 4. log(x)/log(2) -> log2 ---- */
static void log2_b(ctx *c, int i) {
  mpfr_log(c->t1, XA, R);
  mpfr_set_ui(c->t2, 2, R);
  mpfr_log(c->t2, c->t2, R);
  mpfr_div(c->r1, c->t1, c->t2, R);
}
static void log2_a(ctx *c, int i) { mpfr_log2(c->r1, XA, R); }
/* 4b. log(x)/const_log2 -> log2 (the cheaper spelling some apps use) */
static void log2c_b(ctx *c, int i) {
  mpfr_log(c->t1, XA, R);
  mpfr_const_log2(c->t2, R);
  mpfr_div(c->r1, c->t1, c->t2, R);
}
/* ---- 5. log(x)/log(10) -> log10 ---- */
static void log10_b(ctx *c, int i) {
  mpfr_log(c->t1, XA, R);
  mpfr_set_ui(c->t2, 10, R);
  mpfr_log(c->t2, c->t2, R);
  mpfr_div(c->r1, c->t1, c->t2, R);
}
static void log10_a(ctx *c, int i) { mpfr_log10(c->r1, XA, R); }
/* ---- 6. exp(x)-1 -> expm1  (x small: |x|<1/64) ---- */
static void expm1_b(ctx *c, int i) {
  mpfr_exp(c->t1, XC, R);
  mpfr_sub_ui(c->r1, c->t1, 1, R);
}
static void expm1_a(ctx *c, int i) { mpfr_expm1(c->r1, XC, R); }
/* ---- 7. log(1+x) -> log1p ---- */
static void log1p_b(ctx *c, int i) {
  mpfr_add_ui(c->t1, XC, 1, R);
  mpfr_log(c->r1, c->t1, R);
}
static void log1p_a(ctx *c, int i) { mpfr_log1p(c->r1, XC, R); }
/* ---- 8. pow(x, (mpfr)n) -> pow_ui(x, n) (n in 2..9) ---- */
static void powi_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, NK[i] % 8 + 2, R);
  mpfr_pow(c->r1, XA, c->t1, R);
}
static void powi_a(ctx *c, int i) { mpfr_pow_ui(c->r1, XA, NK[i] % 8 + 2, R); }
/* 8b. pow(x, 3) -> x*x*x is NOT bit exact; pow_ui(x,3) is.  skip. */
/* ---- 9. pow(x, 0.5) -> sqrt ---- */
static void powhalf_b(ctx *c, int i) {
  mpfr_set_d(c->t1, 0.5, R);
  mpfr_pow(c->r1, XA, c->t1, R);
}
static void powhalf_a(ctx *c, int i) { mpfr_sqrt(c->r1, XA, R); }
/* ---- 9b. pow(x, 1/3 as mpfr) vs cbrt: not the same value; timing only ---- */
static void powthird_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, 1, R);
  mpfr_div_ui(c->t1, c->t1, 3, R);
  mpfr_pow(c->r1, XA, c->t1, R);
}
static void powthird_a(ctx *c, int i) { mpfr_cbrt(c->r1, XA, R); }
/* ---- 10. pow(2, x) -> exp2(x) ---- */
static void exp2_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, 2, R);
  mpfr_pow(c->r1, c->t1, XC, R);
}
static void exp2_a(ctx *c, int i) { mpfr_exp2(c->r1, XC, R); }
/* ---- 10b. exp(x*log 2)->exp2: not identical; skip. pow(10,x)->exp10 ---- */
static void exp10_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, 10, R);
  mpfr_pow(c->r1, c->t1, XC, R);
}
static void exp10_a(ctx *c, int i) { mpfr_exp10(c->r1, XC, R); }
/* ---- 11. mul by mpfr_t holding small integer -> mul_ui ---- */
static void mulk_b(ctx *c, int i) {
  mpfr_set_ui(c->k, NK[i], R);
  mpfr_mul(c->r1, XA, c->k, R);
}
static void mulk_a(ctx *c, int i) { mpfr_mul_ui(c->r1, XA, NK[i], R); }
/* ---- 12. div by mpfr_t holding small integer -> div_ui ---- */
static void divk_b(ctx *c, int i) {
  mpfr_set_ui(c->k, NK[i], R);
  mpfr_div(c->r1, XA, c->k, R);
}
static void divk_a(ctx *c, int i) { mpfr_div_ui(c->r1, XA, NK[i], R); }
/* 12b. same but the integer mpfr_t is already set (loop-invariant/ fact
 * "integer-valued") */
static void divk2_b(ctx *c, int i) { mpfr_div(c->r1, XA, c->k, R); }
static void divk2_a(ctx *c, int i) { mpfr_div_ui(c->r1, XA, c->n, R); }
static void mulk2_b(ctx *c, int i) { mpfr_mul(c->r1, XA, c->k, R); }
static void mulk2_a(ctx *c, int i) { mpfr_mul_ui(c->r1, XA, c->n, R); }
/* ---- 13. add of integer mpfr_t -> add_ui ---- */
static void addk_b(ctx *c, int i) {
  mpfr_set_ui(c->k, NK[i], R);
  mpfr_add(c->r1, XA, c->k, R);
}
static void addk_a(ctx *c, int i) { mpfr_add_ui(c->r1, XA, NK[i], R); }
/* ---- 14. 1/x via set_ui(1) + div -> ui_div ---- */
static void recip_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, 1, R);
  mpfr_div(c->r1, c->t1, XA, R);
}
static void recip_a(ctx *c, int i) { mpfr_ui_div(c->r1, 1, XA, R); }
/* ---- 15. sqrt(a^2+b^2) -> hypot ---- */
static void hypot_b(ctx *c, int i) {
  mpfr_sqr(c->t1, XA, R);
  mpfr_sqr(c->t2, XB, R);
  mpfr_add(c->t1, c->t1, c->t2, R);
  mpfr_sqrt(c->r1, c->t1, R);
}
static void hypot_a(ctx *c, int i) { mpfr_hypot(c->r1, XA, XB, R); }
/* ---- 16. a*b + c*d -> fmma ---- */
static void fmma_b(ctx *c, int i) {
  mpfr_mul(c->t1, XA, XB, R);
  mpfr_mul(c->t2, XC, XD, R);
  mpfr_add(c->r1, c->t1, c->t2, R);
}
static void fmma_a(ctx *c, int i) { mpfr_fmma(c->r1, XA, XB, XC, XD, R); }
/* ---- 17. const_pi inside the loop vs hoisted copy ---- */
static void pi_b(ctx *c, int i) {
  mpfr_const_pi(c->t1, R);
  mpfr_mul(c->r1, XA, c->t1, R);
}
static void pi_a(ctx *c, int i) {
  mpfr_mul(c->r1, XA, c->t4, R);
} /* t4 = pi, hoisted */
/* ---- 18. sub then sgn -> cmp ---- */
static void cmp_b(ctx *c, int i) {
  mpfr_sub(c->t1, XA, XB, R);
  c->n += (mpfr_sgn(c->t1) > 0);
}
static void cmp_a(ctx *c, int i) { c->n += (mpfr_cmp(XA, XB) > 0); }
/* ---- 19. sin(x)/cos(x) -> tan ---- */
static void tan_b(ctx *c, int i) {
  mpfr_sin_cos(c->t1, c->t2, XA, R);
  mpfr_div(c->r1, c->t1, c->t2, R);
}
static void tan_a(ctx *c, int i) { mpfr_tan(c->r1, XA, R); }
/* ---- 20. atan(y/x) with x>0 -> atan2(y,x) (speed + accuracy) ---- */
static void atan2_b(ctx *c, int i) {
  mpfr_div(c->t1, XB, XA, R);
  mpfr_atan(c->r1, c->t1, R);
}
static void atan2_a(ctx *c, int i) { mpfr_atan2(c->r1, XB, XA, R); }
/* ---- 21. exp(y*log(x)) -> pow(x,y) ---- */
static void powexp_b(ctx *c, int i) {
  mpfr_log(c->t1, XA, R);
  mpfr_mul(c->t1, c->t1, XB, R);
  mpfr_exp(c->r1, c->t1, R);
}
static void powexp_a(ctx *c, int i) { mpfr_pow(c->r1, XA, XB, R); }
/* ---- 22. rootn_ui(x,2)->sqrt , rootn_ui(x,3) -> cbrt ---- */
static void root2_b(ctx *c, int i) { mpfr_rootn_ui(c->r1, XA, 2, R); }
static void root2_a(ctx *c, int i) { mpfr_sqrt(c->r1, XA, R); }
/* ---- 23. gamma(n+1) -> fac_ui(n) ---- */
static void fac_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, NK[i] % 50 + 1, R);
  mpfr_gamma(c->r1, c->t1, R);
}
static void fac_a(ctx *c, int i) { mpfr_fac_ui(c->r1, NK[i] % 50, R); }
/* ---- 24. abs(x) when x>=0 -> set / elide ; sqrt(sqr(y)) -> abs(y) ---- */
static void sqrtsqr_b(ctx *c, int i) {
  mpfr_sqr(c->t1, XA, R);
  mpfr_sqrt(c->r1, c->t1, R);
}
static void sqrtsqr_a(ctx *c, int i) { mpfr_abs(c->r1, XA, R); }
/* ---- 25. log(exp(x)) etc: skip.  cos(x)^2 -> 1 - sin^2 : skip. ---- */
/* ---- 26. mul by 2 built with set_d(2.0) -> mul_2ui (variant of existing rule)
 * ---- */
static void muld_b(ctx *c, int i) {
  mpfr_set_d(c->t1, 0.5, R);
  mpfr_mul(c->r1, XA, c->t1, R);
}
static void muld_a(ctx *c, int i) { mpfr_div_2ui(c->r1, XA, 1, R); }
/* ---- 27. sqrt(x) of an mpfr_t with integer value -> sqrt_ui ---- */
static void sqrtui_b(ctx *c, int i) {
  mpfr_set_ui(c->t1, NK[i], R);
  mpfr_sqrt(c->r1, c->t1, R);
}
static void sqrtui_a(ctx *c, int i) { mpfr_sqrt_ui(c->r1, NK[i], R); }
/* ---- 28. exp(x) then ui_div(1,.) -> exp(-x) ---- */
static void expneg_b(ctx *c, int i) {
  mpfr_exp(c->t1, XC, R);
  mpfr_ui_div(c->r1, 1, c->t1, R);
}
static void expneg_a(ctx *c, int i) {
  mpfr_neg(c->t1, XC, R);
  mpfr_exp(c->r1, c->t1, R);
}
/* ---- 29. mul(x, k) with k integer-valued mpfr_t, generic z (big int) ->
 * mul_z: skip ---- */
/* ---- 30. log(x^n) (pow_ui then log) -> n*log(x): changes semantics/rounding;
 * skip ---- */

typedef struct {
  const char *name;
  fn before, after;
  int bitexact_expected;
  const char *note;
} test;

static test TESTS[] = {
    {"sin+cos -> sin_cos", sincos_b, sincos_a, 1, ""},
    {"sinh+cosh -> sinh_cosh", sinhcosh_b, sinhcosh_a, 1, ""},
    {"sqrt+ui_div(1) -> rec_sqrt", recsqrt_b, recsqrt_a, 0, "2 roundings -> 1"},
    {"log/log(2) -> log2", log2_b, log2_a, 0, ""},
    {"log/const_log2 -> log2", log2c_b, log2_a, 0, ""},
    {"log/log(10) -> log10", log10_b, log10_a, 0, ""},
    {"exp-1 -> expm1 (|x|<1/64)", expm1_b, expm1_a, 0, "accuracy"},
    {"log(1+x) -> log1p", log1p_b, log1p_a, 0, "accuracy"},
    {"pow(x,set_ui n) -> pow_ui", powi_b, powi_a, 1, ""},
    {"pow(x,0.5) -> sqrt", powhalf_b, powhalf_a, 1, "x>0 (differs at -0,-inf)"},
    {"pow(x,1/3) vs cbrt", powthird_b, powthird_a, 0,
     "NOT equivalent (1/3 inexact)"},
    {"pow(2,x) -> exp2", exp2_b, exp2_a, 1, ""},
    {"pow(10,x) -> exp10", exp10_b, exp10_a, 1, ""},
    {"set_ui k; mul -> mul_ui", mulk_b, mulk_a, 1, "prec(k)>=64"},
    {"set_ui k; div -> div_ui", divk_b, divk_a, 1, "prec(k)>=64"},
    {"mul by int-valued k -> mul_ui", mulk2_b, mulk2_a, 1,
     "fact: k integer, |k|<2^64"},
    {"div by int-valued k -> div_ui", divk2_b, divk2_a, 1,
     "fact: k integer, |k|<2^64"},
    {"set_ui k; add -> add_ui", addk_b, addk_a, 1, ""},
    {"set_ui 1; div -> ui_div", recip_b, recip_a, 1, ""},
    {"sqrt(a^2+b^2) -> hypot", hypot_b, hypot_a, 0, "3 roundings -> 1"},
    {"a*b+c*d -> fmma", fmma_b, fmma_a, 0, "3 roundings -> 1"},
    {"const_pi in loop -> hoist", pi_b, pi_a, 1, ""},
    {"sub; sgn -> cmp", cmp_b, cmp_a, 1, "flag differences only"},
    {"sin/cos -> tan", tan_b, tan_a, 0, ""},
    {"atan(y/x) -> atan2 (x>0)", atan2_b, atan2_a, 0, "needs x>0"},
    {"exp(y*log x) -> pow", powexp_b, powexp_a, 0, "accuracy"},
    {"rootn_ui(x,2) -> sqrt", root2_b, root2_a, 1, ""},
    {"gamma(n+1) -> fac_ui(n)", fac_b, fac_a, 1, ""},
    {"sqrt(sqr x) -> abs x", sqrtsqr_b, sqrtsqr_a, 0, "exact vs 2 roundings"},
    {"mul by set_d(0.5) -> div_2ui", muld_b, muld_a, 1, ""},
    {"set_ui n; sqrt -> sqrt_ui", sqrtui_b, sqrtui_a, 1, ""},
    {"1/exp(x) -> exp(-x)", expneg_b, expneg_a, 0, ""},
};
#define NT (sizeof(TESTS) / sizeof(TESTS[0]))

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void ctx_init(ctx *c, mpfr_prec_t p) {
  c->p = p;
  mpfr_inits2(p, c->t1, c->t2, c->t3, c->t4, c->r1, c->r2, (mpfr_ptr)0);
  mpfr_init2(c->k, p < 64 ? 64 : p); /* integer holder at working precision */
  mpfr_set_ui(c->k, 12345, R);
  c->n = 12345;
  mpfr_const_pi(c->t4, R);
}
static void ctx_clear(ctx *c) {
  mpfr_clears(c->t1, c->t2, c->t3, c->t4, c->r1, c->r2, c->k, (mpfr_ptr)0);
}

static double time_arm(fn f, ctx *c, long iters) {
  double best = 1e30;
  for (int rep = 0; rep < 5; rep++) {
    double t0 = now();
    for (long j = 0; j < iters; j++)
      f(c, (int)(j & (NIN - 1)));
    double dt = now() - t0;
    if (dt < best)
      best = dt;
  }
  return best / iters * 1e9;
}

static int same(mpfr_t x, mpfr_t y) {
  if (mpfr_nan_p(x) && mpfr_nan_p(y))
    return 1;
  return mpfr_equal_p(x, y) && mpfr_signbit(x) == mpfr_signbit(y);
}

int main(int argc, char **argv) {
  mpfr_prec_t precs[] = {53, 128, 512, 4096};
  const char *only = argc > 1 ? argv[1] : NULL;
  gmp_randstate_t st;
  gmp_randinit_default(st);
  gmp_randseed_ui(st, 42);
  printf("MPFR %s  GMP %s\n", mpfr_get_version(), gmp_version);
  printf("%-34s %6s %11s %11s %8s %s\n", "rewrite", "prec", "before_ns",
         "after_ns", "speedup", "mismatch/NCHK");
  for (unsigned pi = 0; pi < sizeof precs / sizeof precs[0]; pi++) {
    mpfr_prec_t p = precs[pi];
    for (int i = 0; i < NCHK; i++) {
      mpfr_init2(A[i], p);
      mpfr_init2(B[i], p);
      mpfr_init2(C[i], p);
      mpfr_init2(D[i], p);
      mpfr_urandom(A[i], st, R);
      mpfr_mul_ui(A[i], A[i], 7, R);
      mpfr_add_d(A[i], A[i], 0.01, R); /* (0.01, 7] */
      mpfr_urandom(B[i], st, R);
      mpfr_mul_ui(B[i], B[i], 5, R);
      mpfr_add_d(B[i], B[i], 0.01, R);
      mpfr_urandom(C[i], st, R);
      mpfr_sub_d(C[i], C[i], 0.5, R);
      mpfr_div_2ui(C[i], C[i], 5, R); /* |c|<1/64 */
      mpfr_urandom(D[i], st, R);
      mpfr_add_d(D[i], D[i], 0.5, R);
      NK[i] = 3 + gmp_urandomm_ui(st, 1000000);
    }
    ctx c;
    ctx_init(&c, p);
    for (unsigned t = 0; t < NT; t++) {
      if (only && !strstr(TESTS[t].name, only))
        continue;
      /* correctness */
      int mism = 0;
      for (int i = 0; i < NCHK; i++) {
        mpfr_set_ui(c.k, 12345, R);
        c.n = 12345;
        TESTS[t].before(&c, i);
        mpfr_set(c.t3, c.r1, R); /* stash r1 */
        mpfr_t r2b;
        mpfr_init2(r2b, p);
        mpfr_set(r2b, c.r2, R);
        TESTS[t].after(&c, i);
        if (TESTS[t].before != cmp_b &&
            (!same(c.t3, c.r1) ||
             ((TESTS[t].before == sincos_b || TESTS[t].before == sinhcosh_b) &&
              !same(r2b, c.r2))))
          mism++;
        mpfr_clear(r2b);
      }
      mpfr_set_ui(c.k, 12345, R);
      c.n = 12345;
      /* calibrate */
      long iters = 64;
      double dt;
      for (;;) {
        double t0 = now();
        for (long j = 0; j < iters; j++)
          TESTS[t].before(&c, (int)(j & (NIN - 1)));
        dt = now() - t0;
        if (dt > 0.05)
          break;
        iters *= 2;
      }
      double b = time_arm(TESTS[t].before, &c, iters);
      mpfr_set_ui(c.k, 12345, R);
      c.n = 12345;
      double a = time_arm(TESTS[t].after, &c, iters);
      printf("%-34s %6ld %11.1f %11.1f %7.2fx %d/%d %s\n", TESTS[t].name,
             (long)p, b, a, b / a, mism, NCHK, TESTS[t].note);
      fflush(stdout);
    }
    ctx_clear(&c);
    for (int i = 0; i < NCHK; i++) {
      mpfr_clear(A[i]);
      mpfr_clear(B[i]);
      mpfr_clear(C[i]);
      mpfr_clear(D[i]);
    }
  }
  return 0;
}
