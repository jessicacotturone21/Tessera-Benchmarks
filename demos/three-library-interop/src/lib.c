#include "lib.h"

#include <cblas.h>
#include <stdio.h>
#include <stdlib.h>

PetscErrorCode assemble_laplacian(Mat A, PetscInt m) {
  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < m; i++)
    for (PetscInt j = 0; j < m; j++) {
      PetscInt row = i * m + j, cols[5], nc = 0;
      PetscScalar vals[5];
      cols[nc] = row, vals[nc++] = 4.0;
      if (i > 0) cols[nc] = row - m, vals[nc++] = -1.0;
      if (i < m - 1) cols[nc] = row + m, vals[nc++] = -1.0;
      if (j > 0) cols[nc] = row - 1, vals[nc++] = -1.0;
      if (j < m - 1) cols[nc] = row + 1, vals[nc++] = -1.0;
      PetscCall(MatSetValues(A, 1, &row, nc, cols, vals, INSERT_VALUES));
    }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscFunctionReturn(PETSC_SUCCESS);
}

double *form_gram_matrix(int k, int n, const double *V, double lambda) {
  if (!(lambda > 0)) {
    fprintf(stderr, "form_gram_matrix: lambda must be > 0, got %g\n", lambda);
    abort();
  }
  double *G = malloc(sizeof(double) * n * n);
  if (!G) abort();
  /* Upper triangle of V^T V, then mirrored, so G is full and symmetric. */
  cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, n, k, 1.0, V, n, 0.0, G, n);
  for (int i = 0; i < n; i++) {
    G[i * n + i] += lambda;
    for (int j = 0; j < i; j++)
      G[i * n + j] = G[j * n + i];
  }
  return G;
}
