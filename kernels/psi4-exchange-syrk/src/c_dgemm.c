// Psi4's C_DGEMM wrapper (psi4/src/psi4/libqt/blas_intfc23.cc:327-331):
// row-major arguments, passed to Fortran dgemm with the operands swapped.
// Compiled plainly; Tessera only sees its declaration.
#include "blas_names.h"
extern void BLAS_FN(dgemm)(const char *transa, const char *transb, const int *m,
                           const int *n, const int *k, const double *alpha,
                           const double *a, const int *lda, const double *b,
                           const int *ldb, const double *beta, double *c,
                           const int *ldc);

void C_DGEMM(char transa, char transb, int m, int n, int k, double alpha,
             double *a, int lda, double *b, int ldb, double beta, double *c,
             int ldc) {
  if (m == 0 || n == 0 || k == 0)
    return;
  BLAS_FN(dgemm)
  (&transb, &transa, &n, &m, &k, &alpha, b, &ldb, a, &lda, &beta, c, &ldc);
}
