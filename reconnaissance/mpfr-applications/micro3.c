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
static mpfr_t A[NIN], t1, r1, r2;
typedef void (*fn)(int);
static void pm_b(int i) {
  mpfr_set_d(t1, -0.5, R);
  mpfr_pow(r1, A[i], t1, R);
}
static void pm_a(int i) { mpfr_rec_sqrt(r1, A[i], R); }
static void r3_b(int i) { mpfr_rootn_ui(r1, A[i], 3, R); }
static void r3_a(int i) { mpfr_cbrt(r1, A[i], R); }
static void pw_b(int i) {
  mpfr_set_d(t1, -2.0, R);
  mpfr_pow(r1, A[i], t1, R);
}
static void pw_a(int i) {
  mpfr_sqr(r1, A[i], R);
  mpfr_ui_div(r1, 1, r1, R);
}
static void pw2_a(int i) { mpfr_pow_si(r1, A[i], -2, R); }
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
static int mm(fn b, fn a) {
  int m = 0;
  for (int i = 0; i < NIN; i++) {
    b(i);
    mpfr_set(r2, r1, R);
    a(i);
    if (!mpfr_equal_p(r1, r2))
      m++;
  }
  return m;
}
static void row(const char *n, long p, fn b, fn a) {
  long it = cal(b);
  double x = tm(b, it), y = tm(a, it);
  printf("%-34s %6ld %11.1f %11.1f %7.2fx %d/%d\n", n, p, x, y, x / y, mm(b, a),
         NIN);
}
int main(void) {
  long ps[] = {53, 128, 512, 4096};
  gmp_randstate_t st;
  gmp_randinit_default(st);
  gmp_randseed_ui(st, 5);
  for (int k = 0; k < 4; k++) {
    long p = ps[k];
    mpfr_inits2(p, t1, r1, r2, (mpfr_ptr)0);
    for (int i = 0; i < NIN; i++) {
      mpfr_init2(A[i], p);
      mpfr_urandom(A[i], st, R);
      mpfr_mul_ui(A[i], A[i], 9, R);
      mpfr_add_d(A[i], A[i], 0.1, R);
    }
    row("pow(x,-0.5) -> rec_sqrt", p, pm_b, pm_a);
    row("rootn_ui(x,3) -> cbrt", p, r3_b, r3_a);
    row("pow(x,-2.0) -> pow_si(x,-2)", p, pw_b, pw2_a);
    row("pow(x,-2.0) -> 1/sqr (NOT exact)", p, pw_b, pw_a);
    mpfr_clears(t1, r1, r2, (mpfr_ptr)0);
    for (int i = 0; i < NIN; i++)
      mpfr_clear(A[i]);
  }
  return 0;
}
