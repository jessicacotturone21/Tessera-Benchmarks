/* The manual arm's solver: what a programmer who knows that the five-point
   matrix has bandwidth nx below and above the diagonal would call instead of
   r8mat_fs. Same arguments as r8mat_fs plus kl and ku; copies the band into
   LAPACK band storage and calls dgbsv. No check: the bandwidth is known. */
#include "blas_names.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void BLAS_FN(dgbsv)(const int *n, const int *kl, const int *ku,
                           const int *nrhs, double *ab, const int *ldab,
                           int *ipiv, double *b, const int *ldb, int *info);

void r8mat_fs_band(int n, int kl, int ku, double a[], double x[]) {
  int ldab = 2 * kl + ku + 1, nrhs = 1, info = 0;
  double *ab = (double *)malloc(sizeof(double) * (size_t)ldab * n);
  int *ipiv = (int *)malloc(sizeof(int) * n);
  for (int j = 0; j < n; ++j) {
    double *abj = ab + (size_t)j * ldab;
    int lo = j - ku > 0 ? j - ku : 0, hi = j + kl < n - 1 ? j + kl : n - 1;
    memset(abj, 0, sizeof(double) * ldab);
    for (int i = lo; i <= hi; ++i)
      abj[kl + ku + i - j] = a[i + (size_t)j * n];
  }
  BLAS_FN(dgbsv)(&n, &kl, &ku, &nrhs, ab, &ldab, ipiv, x, &n, &info);
  free(ipiv);
  free(ab);
  if (info != 0) {
    fprintf(stderr, "R8MAT_FS_BAND - Fatal error! dgbsv info = %d\n", info);
    exit(1);
  }
}
