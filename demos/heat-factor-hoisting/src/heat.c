// Implicit (backward Euler) time stepping of the 1-D heat equation:
//   (I + dt L) u_next = u,   L = tridiag(-1, 2, -1) / h^2,
// with the matrix stored dense and solved with LAPACKE_dgesv every step, as a
// program written without knowing about factorization reuse would. dgesv
// overwrites its matrix, so each step solves on a fresh copy W of A.
//
//   heat n steps            the matrix never changes: factor once is legal
//   -DCHANGE_A              A changes every step: must factor every step
//   -DTWO_MATRICES          alternates between two matrices: must not reuse
//
// No Tessera annotations here: the rule is in tessera_factor.h, which the
// reactant-clang arms inject with -include (and enable with -DTESSERA_FACTOR).
#include "lapacke_names.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void build(int n, double dt, double *A) {
  double h = 1.0 / (n + 1), s = dt / (h * h);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      A[(size_t)i * n + j] =
          i == j ? 1 + 2 * s : (i - j == 1 || j - i == 1 ? -s : 0);
}

__attribute__((noinline)) static void
run(int n, int steps, double *restrict A, double *restrict A2,
    double *restrict W, double *restrict u, int *restrict ipiv, size_t bytes) {
  for (int s = 0; s < steps; ++s) {
#ifdef CHANGE_A
    A[0] += 1e-3;
#endif
#ifdef TWO_MATRICES
    memcpy(W, s % 2 ? A2 : A, bytes);
#else
    memcpy(W, A, bytes);
#endif
    LAPACKE(dgesv)(LAPACK_ROW_MAJOR, n, 1, W, n, ipiv, u, 1);
  }
}

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 500;
  int steps = argc > 2 ? atoi(argv[2]) : 100;
  size_t bytes = sizeof(double) * (size_t)n * n;
  double *A = malloc(bytes), *A2 = malloc(bytes), *W = malloc(bytes);
  double *u = malloc(sizeof(double) * n);
  int *ipiv = malloc(sizeof(int) * n);
  build(n, 1e-4, A);
  build(n, 2e-4, A2);
  for (int i = 0; i < n; ++i)
    u[i] = (i > n / 4 && i < 3 * n / 4) ? 1.0 : 0.0;
  double t0 = now();
  run(n, steps, A, A2, W, u, ipiv, bytes);
  double t = now() - t0;
  double sum = 0;
  for (int i = 0; i < n; ++i)
    sum += u[i] * (i + 1);
  printf("heat n=%d steps=%d time_s=%.6f checksum=%.15e\n", n, steps, t, sum);
  return 0;
}
