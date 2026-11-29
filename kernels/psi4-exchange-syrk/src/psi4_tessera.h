/* Annotations for Psi4's BLAS wrapper. With PSI4_TESSERA defined, C_DGEMM is a
   tessera op, and a product of a matrix with its own transpose,
   C = alpha * A * A^T + beta * C, becomes a symmetric rank-k update (dsyrk),
   which does half the multiplications. The rule fires only where the two
   operands are the same matrix with the same leading dimension. */
#ifndef PSI4_TESSERA_H
#define PSI4_TESSERA_H
#include "blas_names.h"
#include <stdlib.h>

#ifdef PSI4_TESSERA
__attribute__((tessera_op("blas.gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)")))
#endif
void C_DGEMM(char transa, char transb, int m, int n, int k, double alpha, double *a, int lda, double *b, int ldb,
             double beta, double *c, int ldc);

extern void BLAS_FN(dsyrk)(const char *uplo, const char *trans, const int *n,
                           const int *k, const double *alpha, const double *a,
                           const int *lda, const double *beta, double *c,
                           const int *ldc);

/* C = alpha * A * A^T + beta * C for a row-major m x k matrix A, through dsyrk.
   C is not assumed symmetric: the product goes into a scratch buffer, which is
   then added to every element of C, as gemm would. With beta == 0, C is not
   read, as gemm doesn't read it either. */
#ifdef PSI4_TESSERA
__attribute__((tessera_op("tl.gemm_aat(m, k, alpha, a, lda, beta, c, ldc)")))
#endif
__attribute__((noinline)) static void
tl_gemm_aat(int m, int k, double alpha, double *a, int lda, double beta,
            double *c, int ldc) {
  static double *scratch = NULL;
  static size_t capacity = 0;
  if (m == 0 || k == 0)
    return;
  if ((size_t)m * m > capacity) {
    free(scratch);
    capacity = (size_t)m * m;
    scratch = (double *)malloc(sizeof(double) * capacity);
  }
  /* Row-major A (m x k) is column-major A^T (k x m), so S = A A^T is Fortran
     dsyrk with trans = 'T'. The 'L' triangle of the column-major result is the
     upper triangle of the row-major one: S[i][j] for i <= j. */
  const char uplo = 'L', trans = 'T';
  const double one = 1.0, zero = 0.0;
  BLAS_FN(dsyrk)(&uplo, &trans, &m, &k, &one, a, &lda, &zero, scratch, &m);
  for (int i = 0; i < m; ++i)
    for (int j = i; j < m; ++j) {
      double s = alpha * scratch[(size_t)i * m + j];
      if (beta == 0.0) {
        c[(size_t)i * ldc + j] = s;
        c[(size_t)j * ldc + i] = s;
      } else {
        c[(size_t)i * ldc + j] = s + beta * c[(size_t)i * ldc + j];
        if (j != i)
          c[(size_t)j * ldc + i] = s + beta * c[(size_t)j * ldc + i];
      }
    }
}

#ifdef PSI4_TESSERA
/* 78 is 'N' and 84 is 'T'. */
#pragma optimize                                                               \
    "if a == b && transa == 78 && transb == 84 && lda == ldb && m == n, blas.gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) -> tl.gemm_aat(m, k, alpha, a, lda, beta, c, ldc)"
#endif
#endif
