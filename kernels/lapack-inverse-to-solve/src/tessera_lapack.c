/*
 * Implementations for the wrappers declared in tessera_lapack.h.
 *
 * Compile this as its own translation unit and WITHOUT
 * -DTESSERA_ENABLE_ANNOTATIONS, so the annotations apply only at the call
 * sites in the benchmark. noinline is belt-and-braces in case this ends up
 * compiled together with the benchmark: if these bodies get inlined, the
 * tessera.call sites disappear and nothing matches.
 */

#include "tessera_lapack.h"

#include <cblas.h>
#include <lapacke.h>
#include <stdlib.h>
#include <string.h>

__attribute__((noinline))
void tsr_inv(double *a, int n) {
  lapack_int *ipiv = (lapack_int *)malloc((size_t)n * sizeof(lapack_int));
  LAPACKE_dgetrf(LAPACK_ROW_MAJOR, n, n, a, n, ipiv);
  LAPACKE_dgetri(LAPACK_ROW_MAJOR, n, a, n, ipiv);
  free(ipiv);
}

__attribute__((noinline))
void tsr_matvec(double *y, const double *a, const double *x, int n) {
  cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n,
              1.0, a, n, x, 1, 0.0, y, 1);
}

__attribute__((noinline))
void tsr_solve(double *out, const double *a, const double *b, int n) {
  /* dgesv overwrites both its matrix and its RHS, so work on copies and
     leave the caller's a and b intact. This is what makes solve a pure
     value-level replacement for inv-then-multiply. */
  double *acopy = (double *)malloc((size_t)n * n * sizeof(double));
  lapack_int *ipiv = (lapack_int *)malloc((size_t)n * sizeof(lapack_int));
  memcpy(acopy, a, (size_t)n * n * sizeof(double));
  memcpy(out, b, (size_t)n * sizeof(double));

  LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, acopy, n, ipiv, out, 1);

  free(ipiv);
  free(acopy);
}
