/*
 * Second batch: rewrites motivated by specific applications.
 *  - fplll FP_NR<mpfr_t>::addmul = mpfr_fma(d, b, c, d)   (reverse: fma ->
 * mul+add)
 *  - fplll squared_norm: addmul(v[i], v[i]) = fma(d, x, x, d) (-> sqr + add)
 *  - fplll dot_product loop vs mpfr_dot (n = 64)
 *  - mpreal pow(x, 0.5) = mpfr_set_d + mpfr_pow  -> sqrt (with sign guard)
 *  - mpreal pow(x, 2.0) = mpfr_set_d + mpfr_pow  -> sqr
 *  - mpreal pow(x, (long long)3) = mpfr_pow(x, mpreal(3)) -> pow_si
 *  - pow_si vs pow over n in {2,3,5,17} separately
 */
#include <gmp.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define R MPFR_RNDN
#define NIN 64
#define DOTN 64

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static mpfr_t A[NIN], B[NIN], Z[NIN];
static mpfr_t t1, t2, r1, r2;
static mpfr_ptr VA[DOTN], VB[DOTN];
static long NPOW = 3;

typedef void (*fn)(int i);
static void fma_b(int i) { mpfr_fma(r1, A[i], B[i], Z[i], R); }
static void fma_a(int i) {
  mpfr_mul(t1, A[i], B[i], R);
  mpfr_add(r1, t1, Z[i], R);
}
static void fsq_b(int i) { mpfr_fma(r1, A[i], A[i], Z[i], R); }
static void fsq_a(int i) {
  mpfr_sqr(t1, A[i], R);
  mpfr_add(r1, t1, Z[i], R);
}
static void dotf_b(int i) {
  (void)i;
  mpfr_mul(r1, A[0], B[0], R);
  for (int k = 1; k < DOTN; k++)
    mpfr_fma(r1, A[k], B[k], r1, R);
}
static void dotm_b(int i) {
  (void)i;
  mpfr_mul(r1, A[0], B[0], R);
  for (int k = 1; k < DOTN; k++) {
    mpfr_mul(t1, A[k], B[k], R);
    mpfr_add(r1, r1, t1, R);
  }
}
static void dot_a(int i) {
  (void)i;
  mpfr_dot(r1, VA, VB, DOTN, R);
}
static void phalf_b(int i) {
  mpfr_set_d(t1, 0.5, R);
  mpfr_pow(r1, A[i], t1, R);
}
static void phalf_a(int i) {
  if (!mpfr_signbit(A[i]) || mpfr_regular_p(A[i]))
    mpfr_sqrt(r1, A[i], R);
  else {
    mpfr_set_d(t1, 0.5, R);
    mpfr_pow(r1, A[i], t1, R);
  }
}
static void ptwo_b(int i) {
  mpfr_set_d(t1, 2.0, R);
  mpfr_pow(r1, A[i], t1, R);
}
static void ptwo_a(int i) { mpfr_sqr(r1, A[i], R); }
static void pn_b(int i) {
  mpfr_set_si(t1, NPOW, R);
  mpfr_pow(r1, A[i], t1, R);
}
static void pn_a(int i) { mpfr_pow_si(r1, A[i], NPOW, R); }

static double time_arm(fn f, long iters) {
  double best = 1e30;
  for (int rep = 0; rep < 5; rep++) {
    double t0 = now();
    for (long j = 0; j < iters; j++)
      f((int)(j & (NIN - 1)));
    double dt = now() - t0;
    if (dt < best)
      best = dt;
  }
  return best / iters * 1e9;
}
static long calib(fn f) {
  long it = 16;
  for (;;) {
    double t0 = now();
    for (long j = 0; j < it; j++)
      f((int)(j & (NIN - 1)));
    if (now() - t0 > 0.05)
      return it;
    it *= 2;
  }
}

static int mism(fn b, fn a) {
  int m = 0;
  for (int i = 0; i < NIN; i++) {
    b(i);
    mpfr_set(r2, r1, R);
    a(i);
    if (!(mpfr_equal_p(r1, r2) || (mpfr_nan_p(r1) && mpfr_nan_p(r2))))
      m++;
  }
  return m;
}

static void row(const char *name, mpfr_prec_t p, fn b, fn a) {
  long it = calib(b);
  double tb = time_arm(b, it), ta = time_arm(a, it);
  printf("%-40s %6ld %11.1f %11.1f %7.2fx %d/%d\n", name, (long)p, tb, ta,
         tb / ta, mism(b, a), NIN);
  fflush(stdout);
}

int main(void) {
  mpfr_prec_t precs[] = {53, 128, 212, 512, 4096};
  gmp_randstate_t st;
  gmp_randinit_default(st);
  gmp_randseed_ui(st, 7);
  printf("MPFR %s\n%-40s %6s %11s %11s %8s %s\n", mpfr_get_version(), "rewrite",
         "prec", "before_ns", "after_ns", "speedup", "mismatch");
  for (unsigned pi = 0; pi < sizeof precs / sizeof *precs; pi++) {
    mpfr_prec_t p = precs[pi];
    mpfr_inits2(p, t1, t2, r1, r2, (mpfr_ptr)0);
    for (int i = 0; i < NIN; i++) {
      mpfr_inits2(p, A[i], B[i], Z[i], (mpfr_ptr)0);
      mpfr_urandom(A[i], st, R);
      mpfr_add_d(A[i], A[i], 0.01, R);
      mpfr_urandom(B[i], st, R);
      mpfr_sub_d(B[i], B[i], 0.5, R);
      mpfr_urandom(Z[i], st, R);
      mpfr_mul_ui(Z[i], Z[i], 3, R);
      if (i < DOTN) {
        VA[i] = A[i];
        VB[i] = B[i];
      }
    }
    row("fplll addmul: fma -> mul+add", p, fma_b, fma_a);
    row("fplll sqnorm: fma(x,x,z) -> sqr+add", p, fsq_b, fsq_a);
    row("dot64: fma loop -> mul+add loop", p, dotf_b, dotm_b);
    row("dot64: fma loop -> mpfr_dot", p, dotf_b, dot_a);
    row("mpreal pow(x,0.5) -> guarded sqrt", p, phalf_b, phalf_a);
    row("mpreal pow(x,2.0) -> sqr", p, ptwo_b, ptwo_a);
    long ns[] = {2, 3, 5, 17, -1, -2};
    for (unsigned k = 0; k < sizeof ns / sizeof *ns; k++) {
      char nm[64];
      NPOW = ns[k];
      snprintf(nm, sizeof nm, "pow(x,set_si %ld) -> pow_si", NPOW);
      row(nm, p, pn_b, pn_a);
    }
    mpfr_clears(t1, t2, r1, r2, (mpfr_ptr)0);
    for (int i = 0; i < NIN; i++)
      mpfr_clears(A[i], B[i], Z[i], (mpfr_ptr)0);
  }
  return 0;
}
