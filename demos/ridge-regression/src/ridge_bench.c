/*
 * Ridge regression, min |V x - y|^2 + lambda |x|^2, by its normal equations
 * (V^T V + lambda I) x = V^T y: form the Gram matrix with the gram library,
 * then solve with LAPACK's general solver, LU.
 *
 * This file has no Tessera annotation. The guarantee that G is SPD is in the
 * gram library's header and the LU -> Cholesky rule in LAPACK's (lapacke.h).
 * -DMANUAL_CHOLESKY instead calls LAPACKE_dposv by hand, which is what the
 * rewrite should match.
 *
 *   ridge_bench n [reps]     prints per rep: n form_seconds solve_seconds
 *                            then the relative residual of the last solve
 */
#include "gram.h"

#include <cblas.h>
#include <lapacke.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1000;
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  int k = 2 * n; /* more observations than unknowns */
  double lambda = 1e-3;

  double *V = malloc(sizeof(double) * k * n);
  double *y = malloc(sizeof(double) * k);
  double *b = malloc(sizeof(double) * n);
  double *x0 = malloc(sizeof(double) * n);
  lapack_int *ipiv = malloc(sizeof(lapack_int) * n);
  srand(1);
  for (long i = 0; i < (long)k * n; i++) V[i] = rand() / (double)RAND_MAX - 0.5;
  for (int i = 0; i < k; i++) y[i] = rand() / (double)RAND_MAX - 0.5;
  /* The system once more, untouched, for the residual check. */
  double *G0 = form_gram_matrix(k, n, V, lambda);
  cblas_dgemv(CblasRowMajor, CblasTrans, k, n, 1.0, V, n, y, 1, 0.0, x0, 1);

  for (int r = 0; r < reps; r++) {
    double t0 = now();
    double *G = form_gram_matrix(k, n, V, lambda);
    cblas_dgemv(CblasRowMajor, CblasTrans, k, n, 1.0, V, n, y, 1, 0.0, b, 1);
    double t1 = now();
#ifdef MANUAL_CHOLESKY
    lapack_int info = LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', n, 1, G, n, b, 1);
#else
    lapack_int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, G, n, ipiv, b, 1);
#endif
    double t2 = now();
    free(G);
    if (info != 0) {
      fprintf(stderr, "solve failed: info = %d\n", (int)info);
      return 1;
    }
    printf("%d %.6f %.6f\n", n, t1 - t0, t2 - t1);
  }

  /* |G0 x - rhs| / |rhs|, with x in b and the right-hand side in x0. */
  cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n, 1.0, G0, n, b, 1, -1.0, x0, 1);
  double num = 0, den = 0;
  for (int i = 0; i < n; i++) num += x0[i] * x0[i];
  cblas_dgemv(CblasRowMajor, CblasTrans, k, n, 1.0, V, n, y, 1, 0.0, x0, 1);
  for (int i = 0; i < n; i++) den += x0[i] * x0[i];
  printf("residual %.3e\n", sqrt(num / den));
  return 0;
}
