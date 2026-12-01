// Two chained dgemms, C = A*B and then E = C^T*A, written against plain
// OpenBLAS. With tessera_gpu.h's rules, Tessera runs both on cuBLAS when a GPU
// is available, copying each argument to the device and back around each call.
// Checks the result against a naive loop, then times the chain.
// Build with ./build.sh; run as build/bench_gemm [n] [reps].
#include "tessera_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

// C = A*B and E = C^T*A, all n x n and row-major. Not inlined, so the calls
// the passes leave in it are easy to find.
__attribute__((noinline)) static void chain(int n, const double *A,
                                            const double *B, double *C,
                                            double *E) {
  scipy_cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A,
                    n, B, n, 0.0, C, n);
  scipy_cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, n, n, 1.0, C, n,
                    A, n, 0.0, E, n);
}

// The same chain as naive loops, which no rule matches.
static void chainReference(int n, const double *A, const double *B, double *C,
                           double *E) {
  for (int i = 0; i < n * n; ++i)
    C[i] = E[i] = 0.0;
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j)
        C[i * n + j] += A[i * n + k] * B[k * n + j];
  // E[i][j] = sum over k of C[k][i] * A[k][j].
  for (int k = 0; k < n; ++k)
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
        E[i * n + j] += C[k * n + i] * A[k * n + j];
}

static double seconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1024;
  int reps = argc > 2 ? atoi(argv[2]) : 10;
  size_t size = (size_t)n * n;
  double *A = malloc(size * sizeof(double));
  double *B = malloc(size * sizeof(double));
  double *C = malloc(size * sizeof(double));
  double *E = malloc(size * sizeof(double));
  double *refC = malloc(size * sizeof(double));
  double *refE = malloc(size * sizeof(double));
  if (!A || !B || !C || !E || !refC || !refE) {
    fprintf(stderr, "out of memory\n");
    return 1;
  }
  srand(1);
  for (size_t i = 0; i < size; ++i) {
    A[i] = (double)rand() / RAND_MAX - 0.5;
    B[i] = (double)rand() / RAND_MAX - 0.5;
  }

  // The first run also checks the result, and sets up CUDA and cuBLAS outside
  // the timed runs.
  chain(n, A, B, C, E);
  chainReference(n, A, B, refC, refE);
  double maxErr = 0.0, maxRef = 0.0;
  for (size_t i = 0; i < size; ++i) {
    maxErr = fmax(maxErr, fabs(E[i] - refE[i]));
    maxRef = fmax(maxRef, fabs(refE[i]));
  }
  double relErr = maxErr / maxRef;

  double start = seconds();
  for (int r = 0; r < reps; ++r)
    chain(n, A, B, C, E);
  double perRep = (seconds() - start) / reps;

  printf("n=%d gpu=%s relerr=%.2e time=%.3f ms\n", n,
         tessera_has_gpu() ? "yes" : "no", relErr, perRep * 1e3);
  free(A);
  free(B);
  free(C);
  free(E);
  free(refC);
  free(refE);
  if (!(relErr < 1e-10)) {
    fprintf(stderr, "wrong result\n");
    return 1;
  }
  return 0;
}
