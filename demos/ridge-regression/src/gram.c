#include "gram.h"

#include <cblas.h>
#include <stdio.h>
#include <stdlib.h>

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
