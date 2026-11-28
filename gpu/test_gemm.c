// Checks tessera_cublas_dgemm against scipy_cblas_dgemm for both layouts and
// all four transpose combinations. Build and run with ./test_gemm.sh.
#include "tessera_gpu.h"
#include <math.h>
#include <stdio.h>

enum { M = 3, N = 4, K = 5 };

// Fills a rows x cols matrix with values that differ in every entry.
static void fill(double *x, int rows, int cols, int seed) {
  for (int i = 0; i < rows * cols; ++i)
    x[i] = (double)((i * 7 + seed * 13) % 17) - 8.0;
}

int main(void) {
  if (!tessera_has_gpu()) {
    fprintf(stderr, "no usable GPU\n");
    return 1;
  }

  enum CBLAS_ORDER layouts[] = {CblasRowMajor, CblasColMajor};
  enum CBLAS_TRANSPOSE trans[] = {CblasNoTrans, CblasTrans};
  int failures = 0;
  for (int l = 0; l < 2; ++l)
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        enum CBLAS_ORDER layout = layouts[l];
        enum CBLAS_TRANSPOSE ta = trans[a], tb = trans[b];

        // op(A) is M x K and op(B) is K x N, so A and B are stored with
        // their dimensions swapped when transposed. C is M x N.
        int aRows = ta == CblasNoTrans ? M : K, aCols = M + K - aRows;
        int bRows = tb == CblasNoTrans ? K : N, bCols = K + N - bRows;
        int rowMajor = layout == CblasRowMajor;
        int lda = rowMajor ? aCols : aRows;
        int ldb = rowMajor ? bCols : bRows;
        int ldc = rowMajor ? N : M;

        double A[M * K], B[K * N], cpu[M * N], gpu[M * N];
        fill(A, aRows, aCols, 1);
        fill(B, bRows, bCols, 2);
        fill(cpu, M, N, 3);
        fill(gpu, M, N, 3);
        double alpha = 1.5, beta = 0.5; // beta != 0 checks that C is read

        scipy_cblas_dgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta,
                          cpu, ldc);

        double *dA = tessera_to_device(A, sizeof A);
        double *dB = tessera_to_device(B, sizeof B);
        double *dC = tessera_to_device(gpu, sizeof gpu);
        tessera_cublas_dgemm(layout, ta, tb, M, N, K, alpha, dA, lda, dB, ldb,
                             beta, dC, ldc);
        tessera_from_device(gpu, dC, sizeof gpu);
        tessera_free_device(dA);
        tessera_free_device(dB);
        tessera_free_device(dC);

        double err = 0;
        for (int i = 0; i < M * N; ++i)
          err = fmax(err, fabs(cpu[i] - gpu[i]));
        int ok = err < 1e-12;
        failures += !ok;
        printf("%s %s %s  max error %g  %s\n", rowMajor ? "row" : "col",
               ta == CblasNoTrans ? "N" : "T", tb == CblasNoTrans ? "N" : "T",
               err, ok ? "ok" : "FAIL");
      }

  printf(failures ? "%d FAILED\n" : "all passed\n", failures);
  return failures != 0;
}
