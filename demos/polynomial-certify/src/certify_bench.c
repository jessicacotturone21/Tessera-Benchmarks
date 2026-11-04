/*
 * Fit a polynomial, then certify its error: a small version of what Sollya's
 * supnorm does. Three libraries, each with its rules in its own header, and
 * none in this file:
 *
 *   p(x) = sum_{k <= d} c_k T_k(2x - 1)  approximates  f(x) = atan(x)  on [0, 1]
 *
 *   1. LAPACK: c by least squares on K points, through the normal equations
 *      (V^T V + lambda I) c = V^T f. gram.h guarantees that the Gram matrix
 *      is SPD, and lapacke.h's rule solves by Cholesky (dposv), not LU (dgesv).
 *   2. MPFR: the largest |f - p| over S points in 128-bit arithmetic, an
 *      estimate from below of the error sup |f - p|.
 *   3. MPFI: a proven upper bound on it. [0, 1] is cut into M pieces X, and on
 *      each, by the mean-value form,
 *        (f - p)(X)  is contained in  (f - p)(m) + (f' - p')(X) (X - m),
 *      with m the midpoint of X.
 *
 * Steps 2 and 3 multiply and divide by literal powers of two throughout:
 * t = 2x - 1, Clenshaw's recurrence b = 2 t b1 - b2 + c, dp/dx = 2 dp/dt,
 * midpoints (a + b) / 2. The rules in mpfr.h and mpfi.h make those exponent
 * shifts (mpfr_mul_2ui, mpfi_mul_2ui, ...), settled at compile time. MPFR's
 * own mpfr_mul_ui/mpfr_div_ui macros already do this for points; built with
 * -DMPFR_USE_NO_MACRO, it is the rule instead. MPFI has no such macros.
 *
 *   certify_bench [d K S M]      defaults: 10 4000 20000 16384
 */
#include "gram.h"

#include <cblas.h>
#include <lapacke.h>
#include <math.h>
#include <mpfi.h>
#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define PREC 128

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

/* T_0 .. T_d at t. */
static void chebyshev(int d, double t, double *T) {
  T[0] = 1.0;
  if (d > 0) T[1] = t;
  for (int k = 2; k <= d; k++) T[k] = 2.0 * t * T[k - 1] - T[k - 2];
}

/* p(x) = sum c_k T_k(2x - 1), by Clenshaw's recurrence, in MPFR. */
static void eval_fr(mpfr_t p, mpfr_t x, const double *c, int d, mpfr_t t, mpfr_t b1, mpfr_t b2,
                    mpfr_t tmp) {
  mpfr_mul_ui(t, x, 2, MPFR_RNDN); /* t = 2x - 1 */
  mpfr_sub_ui(t, t, 1, MPFR_RNDN);
  mpfr_set_zero(b1, 1);
  mpfr_set_zero(b2, 1);
  for (int k = d; k >= 1; k--) { /* b = 2 t b1 - b2 + c_k */
    mpfr_mul(tmp, t, b1, MPFR_RNDN);
    mpfr_mul_ui(tmp, tmp, 2, MPFR_RNDN);
    mpfr_sub(tmp, tmp, b2, MPFR_RNDN);
    mpfr_add_d(tmp, tmp, c[k], MPFR_RNDN);
    mpfr_swap(b2, b1);
    mpfr_swap(b1, tmp);
  }
  mpfr_mul(p, t, b1, MPFR_RNDN); /* p = t b1 - b2 + c_0 */
  mpfr_sub(p, p, b2, MPFR_RNDN);
  mpfr_add_d(p, p, c[0], MPFR_RNDN);
}

/* The same in interval arithmetic, at t (already 2x - 1), with interval
   coefficients c_0 .. c_d: an enclosure of every value the series takes. */
static void eval_fi(mpfi_t p, mpfi_t t, mpfi_t *c, int d, mpfi_t b1, mpfi_t b2, mpfi_t tmp) {
  mpfi_set_si(b1, 0);
  mpfi_set_si(b2, 0);
  for (int k = d; k >= 1; k--) {
    mpfi_mul(tmp, t, b1);
    mpfi_mul_ui(tmp, tmp, 2);
    mpfi_sub(tmp, tmp, b2);
    mpfi_add(tmp, tmp, c[k]);
    mpfi_swap(b2, b1);
    mpfi_swap(b1, tmp);
  }
  mpfi_mul(p, t, b1);
  mpfi_sub(p, p, b2);
  mpfi_add(p, p, c[0]);
}

int main(int argc, char **argv) {
  int d = argc > 1 ? atoi(argv[1]) : 10;
  int K = argc > 2 ? atoi(argv[2]) : 4000;
  int S = argc > 3 ? atoi(argv[3]) : 20000;
  int M = argc > 4 ? atoi(argv[4]) : 16384;
  const int n = d + 1;

  /* 1. LAPACK: the fit. */
  double t0 = now();
  double *V = malloc(sizeof(double) * K * n), *y = malloc(sizeof(double) * K);
  double *c = malloc(sizeof(double) * n);
  lapack_int *ipiv = malloc(sizeof(lapack_int) * n);
  for (int i = 0; i < K; i++) {
    double x = (i + 0.5) / K;
    chebyshev(d, 2.0 * x - 1.0, V + i * n);
    y[i] = atan(x);
  }
  double *G = form_gram_matrix(K, n, V, 1e-14);
  cblas_dgemv(CblasRowMajor, CblasTrans, K, n, 1.0, V, n, y, 1, 0.0, c, 1);
  lapack_int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, G, n, ipiv, c, 1);
  if (info != 0) {
    fprintf(stderr, "fit failed: info = %d\n", (int)info);
    return 1;
  }
  double t1 = now();

  /* 2. MPFR: the largest error on S points. */
  mpfr_t x, fx, px, t, b1, b2, tmp, L;
  mpfr_inits2(PREC, x, fx, px, t, b1, b2, tmp, L, (mpfr_ptr)0);
  mpfr_set_zero(L, 1);
  for (int i = 0; i < S; i++) {
    mpfr_set_ui(x, i, MPFR_RNDN);
    mpfr_div_ui(x, x, S - 1, MPFR_RNDN);
    mpfr_atan(fx, x, MPFR_RNDN);
    eval_fr(px, x, c, d, t, b1, b2, tmp);
    mpfr_sub(fx, fx, px, MPFR_RNDN);
    mpfr_abs(fx, fx, MPFR_RNDN);
    mpfr_max(L, L, fx, MPFR_RNDN);
  }
  double t2 = now();

  /* 3. MPFI: a proven bound. The coefficients of p, and of dp/dt =
     sum' cd_k T_k: cd_{k-1} = cd_{k+1} + 2k c_k, and cd_0 halved. */
  mpfi_t *ci = malloc(sizeof(mpfi_t) * (n + 1)), *cd = malloc(sizeof(mpfi_t) * (n + 1));
  mpfi_t X, Pm, T, F, P, Q, D, E, ib1, ib2, itmp;
  for (int k = 0; k <= n; k++) {
    mpfi_init2(ci[k], PREC), mpfi_init2(cd[k], PREC);
    mpfi_set_d(ci[k], k < n ? c[k] : 0.0);
    mpfi_set_si(cd[k], 0);
  }
  mpfi_inits2(PREC, X, Pm, T, F, P, Q, D, E, ib1, ib2, itmp, (mpfi_ptr)0);
  for (int k = d; k >= 1; k--) {
    mpfi_mul_ui(itmp, ci[k], 2 * k);
    mpfi_add(cd[k - 1], cd[k + 1], itmp);
  }
  mpfi_div_ui(cd[0], cd[0], 2);

  mpfr_t a, b, m, U, bound;
  mpfr_inits2(PREC, a, b, m, U, bound, (mpfr_ptr)0);
  mpfr_set_zero(U, 1);
  mpfr_set_zero(b, 1);
  for (int j = 0; j < M; j++) {
    mpfr_set(a, b, MPFR_RNDN); /* the pieces share their ends, so they cover [0, 1] */
    mpfr_set_ui(b, j + 1, MPFR_RNDN);
    mpfr_div_ui(b, b, M, MPFR_RNDN);
    mpfi_interv_fr(X, a, b);
    mpfr_add(m, a, b, MPFR_RNDN);
    mpfr_div_ui(m, m, 2, MPFR_RNDN);

    /* (f - p)(m) */
    mpfi_set_fr(Pm, m);
    mpfi_atan(F, Pm);
    mpfi_mul_ui(T, Pm, 2);
    mpfi_sub_ui(T, T, 1);
    eval_fi(P, T, ci, d, ib1, ib2, itmp);
    mpfi_sub(E, F, P);

    /* (f' - p')(X), f' = 1 / (1 + x^2), p' = 2 dp/dt */
    mpfi_sqr(Q, X);
    mpfi_add_ui(Q, Q, 1);
    mpfi_ui_div(Q, 1, Q);
    mpfi_mul_ui(T, X, 2);
    mpfi_sub_ui(T, T, 1);
    eval_fi(P, T, cd, d - 1, ib1, ib2, itmp);
    mpfi_mul_ui(P, P, 2);
    mpfi_sub(Q, Q, P);

    /* + (f' - p')(X) (X - m) */
    mpfi_sub_fr(D, X, m);
    mpfi_mul(Q, Q, D);
    mpfi_add(E, E, Q);
    mpfi_mag(bound, E);
    mpfr_max(U, U, bound, MPFR_RNDU);
  }
  double t3 = now();

  printf("time fit %.6f mpfr %.6f mpfi %.6f\n", t1 - t0, t2 - t1, t3 - t2);
  printf("result c0 %.15e\n", c[0]);
  mpfr_printf("result error_estimate %.10Re\n", L);
  mpfr_printf("result error_bound %.10Re\n", U);

  mpfr_clears(x, fx, px, t, b1, b2, tmp, L, a, b, m, U, bound, (mpfr_ptr)0);
  mpfi_clear(X), mpfi_clear(Pm), mpfi_clear(T), mpfi_clear(F), mpfi_clear(P), mpfi_clear(Q);
  mpfi_clear(D), mpfi_clear(E), mpfi_clear(ib1), mpfi_clear(ib2), mpfi_clear(itmp);
  for (int k = 0; k <= n; k++) mpfi_clear(ci[k]), mpfi_clear(cd[k]);
  free(ci), free(cd), free(G), free(V), free(y), free(c), free(ipiv);
  return 0;
}
