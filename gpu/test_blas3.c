// Checks the cuBLAS wrappers for gemv and level 3 (syrk, syr2k, symm, trmm,
// trsm, in single and double precision) against OpenBLAS, for both layouts and
// every side, uplo, transpose and diag. Build and run with ./test_blas3.sh.
//
// Each leading dimension has two elements of padding, and the copies to and
// from the device move exactly what the wrapper's _bytes function says, as
// tessera-gpu-offloading's copies do. The whole of every output array is
// compared, so a wrapper that writes the wrong triangle, the padding, or past
// what _bytes covers fails. Under compute-sanitizer (./test_blas3.sh
// --sanitize), a _bytes that is too small shows as an out-of-bounds read.
#include "tessera_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M = 5, N = 4, K = 3, PAD = 2 };

static const enum CBLAS_ORDER layouts[] = {CblasRowMajor, CblasColMajor};
static const enum CBLAS_UPLO uplos[] = {CblasUpper, CblasLower};
static const enum CBLAS_SIDE sides[] = {CblasLeft, CblasRight};
static const enum CBLAS_TRANSPOSE transes[] = {CblasNoTrans, CblasTrans,
                                               CblasConjTrans};
static const enum CBLAS_DIAG diags[] = {CblasNonUnit, CblasUnit};

// The leading dimension of a rows x cols matrix, with padding.
static int ld(enum CBLAS_ORDER layout, int rows, int cols) {
  return (layout == CblasRowMajor ? cols : rows) + PAD;
}

// The elements a rows x cols matrix with leading dimension ld takes up,
// padding after the last line included.
static size_t count(enum CBLAS_ORDER layout, int rows, int cols, int ld) {
  return (size_t)(layout == CblasRowMajor ? rows : cols) * ld;
}

static const char *name(int v) {
  switch (v) {
  case CblasRowMajor:
    return "row";
  case CblasColMajor:
    return "col";
  case CblasUpper:
    return "U";
  case CblasLower:
    return "L";
  case CblasLeft:
    return "left";
  case CblasRight:
    return "right";
  case CblasNoTrans:
    return "N";
  case CblasTrans:
    return "T";
  case CblasConjTrans:
    return "C";
  case CblasNonUnit:
    return "nonunit";
  case CblasUnit:
    return "unit";
  }
  return "?";
}

static int failures, cases;

// Defines the tests for one precision: T is the element type, P the BLAS
// prefix (s or d), TOL the largest relative error that passes.
#define DEFINE_TESTS(T, P, TOL)                                                \
  /* Every element, padding included, differs and is in [-1, 1]. With          \
     triangular set, the diagonal is in [2, 4], so trsm stays well             \
     conditioned. */                                                           \
  static T *P##mat(size_t n, int seed, int triangular, int ldv) {              \
    T *x = malloc(n * sizeof(T));                                              \
    for (size_t i = 0; i < n; ++i)                                             \
      x[i] = (T)((int)((i * 7 + seed * 13) % 17) - 8) / 8;                     \
    if (triangular)                                                            \
      for (size_t i = 0; i * ldv + i < n; ++i)                                 \
        x[i * ldv + i] = (T)(2 + i % 3);                                       \
    return x;                                                                  \
  }                                                                            \
                                                                               \
  static T *P##copy(const T *x, size_t n) {                                    \
    T *y = malloc(n * sizeof(T));                                              \
    memcpy(y, x, n * sizeof(T));                                               \
    return y;                                                                  \
  }                                                                            \
                                                                               \
  static void P##compare(const char *op, const char *what, const T *cpu,       \
                         const T *gpu, size_t n) {                             \
    double err = 0, scale = 1;                                                 \
    for (size_t i = 0; i < n; ++i) {                                           \
      err = fmax(err, fabs((double)cpu[i] - (double)gpu[i]));                  \
      scale = fmax(scale, fabs((double)cpu[i]));                               \
    }                                                                          \
    ++cases;                                                                   \
    if (!(err / scale <= TOL)) {                                               \
      ++failures;                                                              \
      printf("FAIL %s %s  relative error %g\n", op, what, err / scale);        \
    }                                                                          \
  }                                                                            \
                                                                               \
  static void P##test_rank_k(int two) {                                        \
    const char *op = two ? #P "syr2k" : #P "syrk";                             \
    for (int l = 0; l < 2; ++l)                                                \
      for (int u = 0; u < 2; ++u)                                              \
        for (int t = 0; t < 3; ++t) {                                          \
          enum CBLAS_ORDER lay = layouts[l];                                   \
          enum CBLAS_UPLO uplo = uplos[u];                                     \
          enum CBLAS_TRANSPOSE tr = transes[t];                                \
          /* op(A) and op(B) are N x K; C is N x N. */                         \
          int rows = tr == CblasNoTrans ? N : K, cols = N + K - rows;          \
          int lda = ld(lay, rows, cols), ldb = lda + 1, ldc = ld(lay, N, N);   \
          size_t na = count(lay, rows, cols, lda);                             \
          size_t nb = count(lay, rows, cols, ldb);                             \
          size_t nc = count(lay, N, N, ldc);                                   \
          T *A = P##mat(na, 1, 0, lda), *B = P##mat(nb, 2, 0, ldb);            \
          T *cpu = P##mat(nc, 3, 0, ldc), *gpu = P##copy(cpu, nc);             \
          T alpha = 1.5, beta = 0.5;                                           \
          size_t ba, bb = 0, bc;                                               \
          if (two) {                                                           \
            scipy_cblas_##P##syr2k(lay, uplo, tr, N, K, alpha, A, lda, B, ldb, \
                                   beta, cpu, ldc);                            \
            ba = tessera_cublas_##P##syr2k_bytes(6, lay, uplo, tr, N, K,       \
                                                 alpha, A, lda, B, ldb, beta,  \
                                                 gpu, ldc);                    \
            bb = tessera_cublas_##P##syr2k_bytes(8, lay, uplo, tr, N, K,       \
                                                 alpha, A, lda, B, ldb, beta,  \
                                                 gpu, ldc);                    \
            bc = tessera_cublas_##P##syr2k_bytes(11, lay, uplo, tr, N, K,      \
                                                 alpha, A, lda, B, ldb, beta,  \
                                                 gpu, ldc);                    \
          } else {                                                             \
            scipy_cblas_##P##syrk(lay, uplo, tr, N, K, alpha, A, lda, beta,    \
                                  cpu, ldc);                                   \
            ba = tessera_cublas_##P##syrk_bytes(6, lay, uplo, tr, N, K, alpha, \
                                                A, lda, beta, gpu, ldc);       \
            bc = tessera_cublas_##P##syrk_bytes(9, lay, uplo, tr, N, K, alpha, \
                                                A, lda, beta, gpu, ldc);       \
          }                                                                    \
          T *dA = tessera_to_device(A, ba), *dB = tessera_to_device(B, bb);    \
          T *dC = tessera_to_device(gpu, bc);                                  \
          if (two)                                                             \
            tessera_cublas_##P##syr2k(lay, uplo, tr, N, K, alpha, dA, lda, dB, \
                                      ldb, beta, dC, ldc);                     \
          else                                                                 \
            tessera_cublas_##P##syrk(lay, uplo, tr, N, K, alpha, dA, lda,      \
                                     beta, dC, ldc);                           \
          tessera_from_device(gpu, dC, bc);                                    \
          tessera_free_device(dA);                                             \
          tessera_free_device(dB);                                             \
          tessera_free_device(dC);                                             \
          char what[64];                                                       \
          snprintf(what, sizeof what, "%s %s %s", name(lay), name(uplo),       \
                   name(tr));                                                  \
          P##compare(op, what, cpu, gpu, nc);                                  \
          free(A), free(B), free(cpu), free(gpu);                              \
        }                                                                      \
  }                                                                            \
                                                                               \
  static void P##test_symm(void) {                                             \
    for (int l = 0; l < 2; ++l)                                                \
      for (int s = 0; s < 2; ++s)                                              \
        for (int u = 0; u < 2; ++u) {                                          \
          enum CBLAS_ORDER lay = layouts[l];                                   \
          enum CBLAS_SIDE side = sides[s];                                     \
          enum CBLAS_UPLO uplo = uplos[u];                                     \
          int ka = side == CblasLeft ? M : N;                                  \
          int lda = ld(lay, ka, ka), ldb = ld(lay, M, N), ldc = ldb + 1;       \
          size_t na = count(lay, ka, ka, lda), nb = count(lay, M, N, ldb);     \
          size_t nc = count(lay, M, N, ldc);                                   \
          T *A = P##mat(na, 1, 0, lda), *B = P##mat(nb, 2, 0, ldb);            \
          T *cpu = P##mat(nc, 3, 0, ldc), *gpu = P##copy(cpu, nc);             \
          T alpha = 1.5, beta = 0.5;                                           \
          scipy_cblas_##P##symm(lay, side, uplo, M, N, alpha, A, lda, B, ldb,  \
                                beta, cpu, ldc);                               \
          size_t ba =                                                          \
              tessera_cublas_##P##symm_bytes(6, lay, side, uplo, M, N, alpha,  \
                                             A, lda, B, ldb, beta, gpu, ldc);  \
          size_t bb =                                                          \
              tessera_cublas_##P##symm_bytes(8, lay, side, uplo, M, N, alpha,  \
                                             A, lda, B, ldb, beta, gpu, ldc);  \
          size_t bc =                                                          \
              tessera_cublas_##P##symm_bytes(11, lay, side, uplo, M, N, alpha, \
                                             A, lda, B, ldb, beta, gpu, ldc);  \
          T *dA = tessera_to_device(A, ba), *dB = tessera_to_device(B, bb);    \
          T *dC = tessera_to_device(gpu, bc);                                  \
          tessera_cublas_##P##symm(lay, side, uplo, M, N, alpha, dA, lda, dB,  \
                                   ldb, beta, dC, ldc);                        \
          tessera_from_device(gpu, dC, bc);                                    \
          tessera_free_device(dA);                                             \
          tessera_free_device(dB);                                             \
          tessera_free_device(dC);                                             \
          char what[64];                                                       \
          snprintf(what, sizeof what, "%s %s %s", name(lay), name(side),       \
                   name(uplo));                                                \
          P##compare(#P "symm", what, cpu, gpu, nc);                           \
          free(A), free(B), free(cpu), free(gpu);                              \
        }                                                                      \
  }                                                                            \
                                                                               \
  static void P##test_tri(int solve) {                                         \
    const char *op = solve ? #P "trsm" : #P "trmm";                            \
    for (int l = 0; l < 2; ++l)                                                \
      for (int s = 0; s < 2; ++s)                                              \
        for (int u = 0; u < 2; ++u)                                            \
          for (int t = 0; t < 3; ++t)                                          \
            for (int d = 0; d < 2; ++d) {                                      \
              enum CBLAS_ORDER lay = layouts[l];                               \
              enum CBLAS_SIDE side = sides[s];                                 \
              enum CBLAS_UPLO uplo = uplos[u];                                 \
              enum CBLAS_TRANSPOSE tr = transes[t];                            \
              enum CBLAS_DIAG diag = diags[d];                                 \
              int ka = side == CblasLeft ? M : N;                              \
              int lda = ld(lay, ka, ka), ldb = ld(lay, M, N);                  \
              size_t na = count(lay, ka, ka, lda);                             \
              size_t nb = count(lay, M, N, ldb);                               \
              T *A = P##mat(na, 1, 1, lda);                                    \
              T *cpu = P##mat(nb, 2, 0, ldb), *gpu = P##copy(cpu, nb);         \
              T alpha = 1.5;                                                   \
              size_t ba, bb;                                                   \
              if (solve) {                                                     \
                scipy_cblas_##P##trsm(lay, side, uplo, tr, diag, M, N, alpha,  \
                                      A, lda, cpu, ldb);                       \
                ba = tessera_cublas_##P##trsm_bytes(8, lay, side, uplo, tr,    \
                                                    diag, M, N, alpha, A, lda, \
                                                    gpu, ldb);                 \
                bb = tessera_cublas_##P##trsm_bytes(10, lay, side, uplo, tr,   \
                                                    diag, M, N, alpha, A, lda, \
                                                    gpu, ldb);                 \
              } else {                                                         \
                scipy_cblas_##P##trmm(lay, side, uplo, tr, diag, M, N, alpha,  \
                                      A, lda, cpu, ldb);                       \
                ba = tessera_cublas_##P##trmm_bytes(8, lay, side, uplo, tr,    \
                                                    diag, M, N, alpha, A, lda, \
                                                    gpu, ldb);                 \
                bb = tessera_cublas_##P##trmm_bytes(10, lay, side, uplo, tr,   \
                                                    diag, M, N, alpha, A, lda, \
                                                    gpu, ldb);                 \
              }                                                                \
              T *dA = tessera_to_device(A, ba),                                \
                *dB = tessera_to_device(gpu, bb);                              \
              if (solve)                                                       \
                tessera_cublas_##P##trsm(lay, side, uplo, tr, diag, M, N,      \
                                         alpha, dA, lda, dB, ldb);             \
              else                                                             \
                tessera_cublas_##P##trmm(lay, side, uplo, tr, diag, M, N,      \
                                         alpha, dA, lda, dB, ldb);             \
              tessera_from_device(gpu, dB, bb);                                \
              tessera_free_device(dA);                                         \
              tessera_free_device(dB);                                         \
              char what[64];                                                   \
              snprintf(what, sizeof what, "%s %s %s %s %s", name(lay),         \
                       name(side), name(uplo), name(tr), name(diag));          \
              P##compare(op, what, cpu, gpu, nb);                              \
              free(A), free(cpu), free(gpu);                                   \
            }                                                                  \
  }                                                                            \
                                                                               \
  /* gemv: A is M x N; X and Y at every stride in incs. Y is compared over     \
     its whole span, the elements between the strided ones included. */        \
  static void P##test_gemv(void) {                                             \
    static const int incs[] = {1, 2, -1, -3};                                  \
    for (int l = 0; l < 2; ++l)                                                \
      for (int t = 0; t < 3; ++t)                                              \
        for (int ix = 0; ix < 4; ++ix)                                         \
          for (int iy = 0; iy < 4; ++iy) {                                     \
            enum CBLAS_ORDER lay = layouts[l];                                 \
            enum CBLAS_TRANSPOSE tr = transes[t];                              \
            int incx = incs[ix], incy = incs[iy];                              \
            int lda = ld(lay, M, N);                                           \
            T alpha = 1.5, beta = 0.5;                                         \
            size_t ba = tessera_cublas_##P##gemv_bytes(                        \
                5, lay, tr, M, N, alpha, NULL, lda, NULL, incx, beta, NULL,    \
                incy);                                                         \
            size_t bx = tessera_cublas_##P##gemv_bytes(                        \
                7, lay, tr, M, N, alpha, NULL, lda, NULL, incx, beta, NULL,    \
                incy);                                                         \
            size_t by = tessera_cublas_##P##gemv_bytes(                        \
                10, lay, tr, M, N, alpha, NULL, lda, NULL, incx, beta, NULL,   \
                incy);                                                         \
            size_t na = count(lay, M, N, lda), ny = by / sizeof(T);            \
            T *A = P##mat(na, 1, 0, lda),                                      \
              *X = P##mat(bx / sizeof(T), 2, 0, 1);                            \
            T *cpu = P##mat(ny, 3, 0, 1), *gpu = P##copy(cpu, ny);             \
            scipy_cblas_##P##gemv(lay, tr, M, N, alpha, A, lda, X, incx, beta, \
                                  cpu, incy);                                  \
            T *dA = tessera_to_device(A, ba), *dX = tessera_to_device(X, bx);  \
            T *dY = tessera_to_device(gpu, by);                                \
            tessera_cublas_##P##gemv(lay, tr, M, N, alpha, dA, lda, dX, incx,  \
                                     beta, dY, incy);                          \
            tessera_from_device(gpu, dY, by);                                  \
            tessera_free_device(dA);                                           \
            tessera_free_device(dX);                                           \
            tessera_free_device(dY);                                           \
            char what[64];                                                     \
            snprintf(what, sizeof what, "%s %s incx %d incy %d", name(lay),    \
                     name(tr), incx, incy);                                    \
            P##compare(#P "gemv", what, cpu, gpu, ny);                         \
            free(A), free(X), free(cpu), free(gpu);                            \
          }                                                                    \
  }                                                                            \
                                                                               \
  static void P##test_all(void) {                                              \
    P##test_gemv();                                                            \
    P##test_rank_k(0);                                                         \
    P##test_rank_k(1);                                                         \
    P##test_symm();                                                            \
    P##test_tri(0);                                                            \
    P##test_tri(1);                                                            \
  }

DEFINE_TESTS(double, d, 1e-12)
DEFINE_TESTS(float, s, 1e-5)

int main(void) {
  if (!tessera_has_gpu()) {
    fprintf(stderr, "no usable GPU\n");
    return 1;
  }
  dtest_all();
  stest_all();
  if (failures)
    printf("%d of %d cases FAILED\n", failures, cases);
  else
    printf("all %d cases passed\n", cases);
  return failures != 0;
}
