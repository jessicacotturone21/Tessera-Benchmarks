#include <mpfr.h>
#include <stdio.h>
#include <time.h>
#define R MPFR_RNDN
#define NIN 64
static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static mpfr_t A[NIN], r1, r2;
typedef void (*fn)(int);
static void sc_b(int i) {
  mpfr_sin(r1, A[i], R);
  mpfr_cos(r2, A[i], R);
}
static void sc_a(int i) { mpfr_sin_cos(r1, r2, A[i], R); }
static void sh_b(int i) {
  mpfr_sinh(r1, A[i], R);
  mpfr_cosh(r2, A[i], R);
}
static void sh_a(int i) { mpfr_sinh_cosh(r1, r2, A[i], R); }
static double tm(fn f, long it) {
  double b = 1e30;
  for (int r = 0; r < 5; r++) {
    double t0 = now();
    for (long j = 0; j < it; j++)
      f(j & (NIN - 1));
    double d = now() - t0;
    if (d < b)
      b = d;
  }
  return b / it * 1e9;
}
static long cal(fn f) {
  long it = 16;
  for (;;) {
    double t0 = now();
    for (long j = 0; j < it; j++)
      f(j & (NIN - 1));
    if (now() - t0 > 0.05)
      return it;
    it *= 2;
  }
}
int main(void) {
  long ps[] = {53, 128, 512, 4096};
  int es[] = {-1, 1, 3, 6};
  gmp_randstate_t st;
  gmp_randinit_default(st);
  gmp_randseed_ui(st, 5);
  for (int k = 0; k < 4; k++)
    for (int e = 0; e < 4; e++) {
      long p = ps[k];
      mpfr_inits2(p, r1, r2, (mpfr_ptr)0);
      for (int i = 0; i < NIN; i++) {
        mpfr_init2(A[i], p);
        mpfr_urandom(A[i], st, R);
        mpfr_mul_2si(A[i], A[i], es[e], R);
      }
      long it = cal(sc_b);
      double x = tm(sc_b, it), y = tm(sc_a, it);
      it = cal(sh_b);
      double u = tm(sh_b, it), v = tm(sh_a, it);
      printf("prec=%5ld |x|~2^%-4d sin+cos %9.1f sin_cos %9.1f (%.2fx)   "
             "sinh+cosh %9.1f sinh_cosh %9.1f (%.2fx)\n",
             p, es[e], x, y, x / y, u, v, u / v);
      mpfr_clears(r1, r2, (mpfr_ptr)0);
      for (int i = 0; i < NIN; i++)
        mpfr_clear(A[i]);
    }
  return 0;
}
