#ifndef TESSERA_GPU_H
#define TESSERA_GPU_H

#include <cblas.h>

// -------- CBLAS --------------------------------------
__attribute__((tessera_op("blas.sgemm(layout, ta, tb, M, N, K, alpha, A, lda, "
                          "B, ldb, beta, C, ldc)"),
               tessera_unchanged("A", "B"))) void
scipy_cblas_sgemm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransB,
                  OPENBLAS_CONST blasint M, OPENBLAS_CONST blasint N,
                  OPENBLAS_CONST blasint K, OPENBLAS_CONST float alpha,
                  OPENBLAS_CONST float *A, OPENBLAS_CONST blasint lda,
                  OPENBLAS_CONST float *B, OPENBLAS_CONST blasint ldb,
                  OPENBLAS_CONST float beta, float *C,
                  OPENBLAS_CONST blasint ldc);

__attribute__((tessera_op("blas.dgemm(layout, ta, tb, M, N, K, alpha, A, lda, "
                          "B, ldb, beta, C, ldc)"),
               tessera_unchanged("A", "B"))) void
scipy_cblas_dgemm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransB,
                  OPENBLAS_CONST blasint M, OPENBLAS_CONST blasint N,
                  OPENBLAS_CONST blasint K, OPENBLAS_CONST double alpha,
                  OPENBLAS_CONST double *A, OPENBLAS_CONST blasint lda,
                  OPENBLAS_CONST double *B, OPENBLAS_CONST blasint ldb,
                  OPENBLAS_CONST double beta, double *C,
                  OPENBLAS_CONST blasint ldc);

// ------- GPU Helpers ---------------------------------
__attribute__((pure_tessera_op("gpu.available()"))) int tessera_has_gpu(void);

void *tessera_to_device(const void *host, size_t bytes);

void tessera_from_device(void *host, const void *dev, size_t bytes);

void tessera_free_device(void *device);

// ------- CUBLAS ---------------------------------------
__attribute__((
    tessera_op("cublas.sgemm(layout, ta, tb, M, N, K, alpha, A:dev=in, lda, "
               "B:dev=in, ldb, beta, C:dev=inout, ldc)"),
    tessera_unchanged("A", "B"))) void
tessera_cublas_sgemm(const enum CBLAS_ORDER Order,
                     const enum CBLAS_TRANSPOSE TransA,
                     const enum CBLAS_TRANSPOSE TransB, const blasint M,
                     const blasint N, const blasint K, const float alpha,
                     const float *A, const blasint lda, const float *B,
                     const blasint ldb, const float beta, float *C,
                     const blasint ldc);

__attribute__((
    tessera_op("cublas.dgemm(layout, ta, tb, M, N, K, alpha, A:dev=in, lda, "
               "B:dev=in, ldb, beta, C:dev=inout, ldc)"),
    tessera_unchanged("A", "B"))) void
tessera_cublas_dgemm(const enum CBLAS_ORDER Order,
                     const enum CBLAS_TRANSPOSE TransA,
                     const enum CBLAS_TRANSPOSE TransB, const blasint M,
                     const blasint N, const blasint K, const double alpha,
                     const double *A, const blasint lda, const double *B,
                     const blasint ldb, const double beta, double *C,
                     const blasint ldc);

size_t tessera_cublas_sgemm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_TRANSPOSE TransB,
                                  const blasint M, const blasint N,
                                  const blasint K, const float alpha,
                                  const float *A, const blasint lda,
                                  const float *B, const blasint ldb,
                                  const float beta, float *C,
                                  const blasint ldc);

size_t tessera_cublas_dgemm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_TRANSPOSE TransB,
                                  const blasint M, const blasint N,
                                  const blasint K, const double alpha,
                                  const double *A, const blasint lda,
                                  const double *B, const blasint ldb,
                                  const double beta, double *C,
                                  const blasint ldc);

// --------------- Optimization rules -------------------------------------
#pragma optimize                                                               \
    "if gpu.available(), blas.sgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.sgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.dgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)"

#endif // TESSERA_GPU_H