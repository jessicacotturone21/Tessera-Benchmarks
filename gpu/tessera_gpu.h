#ifndef TESSERA_GPU_H
#define TESSERA_GPU_H

#include <cblas.h>
#include <lapacke.h>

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

// Level 2: y = alpha op(A) x + beta y, A M x N.
__attribute__((tessera_op("blas.sgemv(layout, ta, M, N, alpha, A, lda, X, "
                          "incx, beta, Y, incy)"),
               tessera_unchanged("A", "X"))) void
scipy_cblas_sgemv(OPENBLAS_CONST enum CBLAS_ORDER order,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE trans,
                  OPENBLAS_CONST blasint m, OPENBLAS_CONST blasint n,
                  OPENBLAS_CONST float alpha, OPENBLAS_CONST float *A,
                  OPENBLAS_CONST blasint lda, OPENBLAS_CONST float *X,
                  OPENBLAS_CONST blasint incx, OPENBLAS_CONST float beta,
                  float *Y, OPENBLAS_CONST blasint incy);

__attribute__((tessera_op("blas.dgemv(layout, ta, M, N, alpha, A, lda, X, "
                          "incx, beta, Y, incy)"),
               tessera_unchanged("A", "X"))) void
scipy_cblas_dgemv(OPENBLAS_CONST enum CBLAS_ORDER order,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE trans,
                  OPENBLAS_CONST blasint m, OPENBLAS_CONST blasint n,
                  OPENBLAS_CONST double alpha, OPENBLAS_CONST double *A,
                  OPENBLAS_CONST blasint lda, OPENBLAS_CONST double *X,
                  OPENBLAS_CONST blasint incx, OPENBLAS_CONST double beta,
                  double *Y, OPENBLAS_CONST blasint incy);

// The rest of level 3. The op signatures follow CBLAS argument for argument.
__attribute__((
    tessera_op("blas.ssyrk(layout, uplo, trans, N, K, alpha, A, lda, "
               "beta, C, ldc)"),
    tessera_unchanged("A"))) void
scipy_cblas_ssyrk(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE Trans,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST blasint K,
                  OPENBLAS_CONST float alpha, OPENBLAS_CONST float *A,
                  OPENBLAS_CONST blasint lda, OPENBLAS_CONST float beta,
                  float *C, OPENBLAS_CONST blasint ldc);

__attribute__((
    tessera_op("blas.dsyrk(layout, uplo, trans, N, K, alpha, A, lda, "
               "beta, C, ldc)"),
    tessera_unchanged("A"))) void
scipy_cblas_dsyrk(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE Trans,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST blasint K,
                  OPENBLAS_CONST double alpha, OPENBLAS_CONST double *A,
                  OPENBLAS_CONST blasint lda, OPENBLAS_CONST double beta,
                  double *C, OPENBLAS_CONST blasint ldc);

__attribute__((tessera_op("blas.ssyr2k(layout, uplo, trans, N, K, alpha, A, "
                          "lda, B, ldb, beta, C, ldc)"),
               tessera_unchanged("A", "B"))) void
scipy_cblas_ssyr2k(OPENBLAS_CONST enum CBLAS_ORDER Order,
                   OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                   OPENBLAS_CONST enum CBLAS_TRANSPOSE Trans,
                   OPENBLAS_CONST blasint N, OPENBLAS_CONST blasint K,
                   OPENBLAS_CONST float alpha, OPENBLAS_CONST float *A,
                   OPENBLAS_CONST blasint lda, OPENBLAS_CONST float *B,
                   OPENBLAS_CONST blasint ldb, OPENBLAS_CONST float beta,
                   float *C, OPENBLAS_CONST blasint ldc);

__attribute__((tessera_op("blas.dsyr2k(layout, uplo, trans, N, K, alpha, A, "
                          "lda, B, ldb, beta, C, ldc)"),
               tessera_unchanged("A", "B"))) void
scipy_cblas_dsyr2k(OPENBLAS_CONST enum CBLAS_ORDER Order,
                   OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                   OPENBLAS_CONST enum CBLAS_TRANSPOSE Trans,
                   OPENBLAS_CONST blasint N, OPENBLAS_CONST blasint K,
                   OPENBLAS_CONST double alpha, OPENBLAS_CONST double *A,
                   OPENBLAS_CONST blasint lda, OPENBLAS_CONST double *B,
                   OPENBLAS_CONST blasint ldb, OPENBLAS_CONST double beta,
                   double *C, OPENBLAS_CONST blasint ldc);

__attribute__((tessera_op("blas.ssymm(layout, side, uplo, M, N, alpha, A, lda, "
                          "B, ldb, beta, C, ldc)"),
               tessera_unchanged("A", "B"))) void
scipy_cblas_ssymm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_SIDE Side,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo, OPENBLAS_CONST blasint M,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST float alpha,
                  OPENBLAS_CONST float *A, OPENBLAS_CONST blasint lda,
                  OPENBLAS_CONST float *B, OPENBLAS_CONST blasint ldb,
                  OPENBLAS_CONST float beta, float *C,
                  OPENBLAS_CONST blasint ldc);

__attribute__((tessera_op("blas.dsymm(layout, side, uplo, M, N, alpha, A, lda, "
                          "B, ldb, beta, C, ldc)"),
               tessera_unchanged("A", "B"))) void
scipy_cblas_dsymm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_SIDE Side,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo, OPENBLAS_CONST blasint M,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST double alpha,
                  OPENBLAS_CONST double *A, OPENBLAS_CONST blasint lda,
                  OPENBLAS_CONST double *B, OPENBLAS_CONST blasint ldb,
                  OPENBLAS_CONST double beta, double *C,
                  OPENBLAS_CONST blasint ldc);

__attribute__((tessera_op("blas.strmm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A, lda, B, ldb)"),
               tessera_unchanged("A"))) void
scipy_cblas_strmm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_SIDE Side,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                  OPENBLAS_CONST enum CBLAS_DIAG Diag, OPENBLAS_CONST blasint M,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST float alpha,
                  OPENBLAS_CONST float *A, OPENBLAS_CONST blasint lda, float *B,
                  OPENBLAS_CONST blasint ldb);

__attribute__((tessera_op("blas.dtrmm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A, lda, B, ldb)"),
               tessera_unchanged("A"))) void
scipy_cblas_dtrmm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_SIDE Side,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                  OPENBLAS_CONST enum CBLAS_DIAG Diag, OPENBLAS_CONST blasint M,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST double alpha,
                  OPENBLAS_CONST double *A, OPENBLAS_CONST blasint lda,
                  double *B, OPENBLAS_CONST blasint ldb);

__attribute__((tessera_op("blas.strsm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A, lda, B, ldb)"),
               tessera_unchanged("A"))) void
scipy_cblas_strsm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_SIDE Side,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                  OPENBLAS_CONST enum CBLAS_DIAG Diag, OPENBLAS_CONST blasint M,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST float alpha,
                  OPENBLAS_CONST float *A, OPENBLAS_CONST blasint lda, float *B,
                  OPENBLAS_CONST blasint ldb);

__attribute__((tessera_op("blas.dtrsm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A, lda, B, ldb)"),
               tessera_unchanged("A"))) void
scipy_cblas_dtrsm(OPENBLAS_CONST enum CBLAS_ORDER Order,
                  OPENBLAS_CONST enum CBLAS_SIDE Side,
                  OPENBLAS_CONST enum CBLAS_UPLO Uplo,
                  OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                  OPENBLAS_CONST enum CBLAS_DIAG Diag, OPENBLAS_CONST blasint M,
                  OPENBLAS_CONST blasint N, OPENBLAS_CONST double alpha,
                  OPENBLAS_CONST double *A, OPENBLAS_CONST blasint lda,
                  double *B, OPENBLAS_CONST blasint ldb);

// -------- LAPACKE ------------------------------------
// The solvers with a cuSOLVER rule below, single and double. The op signatures
// follow LAPACKE argument for argument; the info they return is the op's
// result.
__attribute__((tessera_op("lapack.sgetrf(layout, m, n, a, lda, ipiv)")))
lapack_int
scipy_LAPACKE_sgetrf(int matrix_layout, lapack_int m, lapack_int n, float *a,
                     lapack_int lda, lapack_int *ipiv);

__attribute__((tessera_op("lapack.dgetrf(layout, m, n, a, lda, ipiv)")))
lapack_int
scipy_LAPACKE_dgetrf(int matrix_layout, lapack_int m, lapack_int n, double *a,
                     lapack_int lda, lapack_int *ipiv);

__attribute__((
    tessera_op("lapack.sgetrs(layout, trans, n, nrhs, a, lda, ipiv, b, ldb)"),
    tessera_unchanged("a", "ipiv"))) lapack_int
scipy_LAPACKE_sgetrs(int matrix_layout, char trans, lapack_int n,
                     lapack_int nrhs, const float *a, lapack_int lda,
                     const lapack_int *ipiv, float *b, lapack_int ldb);

__attribute__((
    tessera_op("lapack.dgetrs(layout, trans, n, nrhs, a, lda, ipiv, b, ldb)"),
    tessera_unchanged("a", "ipiv"))) lapack_int
scipy_LAPACKE_dgetrs(int matrix_layout, char trans, lapack_int n,
                     lapack_int nrhs, const double *a, lapack_int lda,
                     const lapack_int *ipiv, double *b, lapack_int ldb);

__attribute__((tessera_op(
    "lapack.sgesv(layout, n, nrhs, a, lda, ipiv, b, ldb)"))) lapack_int
scipy_LAPACKE_sgesv(int matrix_layout, lapack_int n, lapack_int nrhs, float *a,
                    lapack_int lda, lapack_int *ipiv, float *b, lapack_int ldb);

__attribute__((tessera_op(
    "lapack.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb)"))) lapack_int
scipy_LAPACKE_dgesv(int matrix_layout, lapack_int n, lapack_int nrhs, double *a,
                    lapack_int lda, lapack_int *ipiv, double *b,
                    lapack_int ldb);

__attribute__((tessera_op("lapack.spotrf(layout, uplo, n, a, lda)"))) lapack_int
scipy_LAPACKE_spotrf(int matrix_layout, char uplo, lapack_int n, float *a,
                     lapack_int lda);

__attribute__((tessera_op("lapack.dpotrf(layout, uplo, n, a, lda)"))) lapack_int
scipy_LAPACKE_dpotrf(int matrix_layout, char uplo, lapack_int n, double *a,
                     lapack_int lda);

__attribute__((
    tessera_op("lapack.spotrs(layout, uplo, n, nrhs, a, lda, b, ldb)"),
    tessera_unchanged("a"))) lapack_int
scipy_LAPACKE_spotrs(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const float *a, lapack_int lda, float *b,
                     lapack_int ldb);

__attribute__((
    tessera_op("lapack.dpotrs(layout, uplo, n, nrhs, a, lda, b, ldb)"),
    tessera_unchanged("a"))) lapack_int
scipy_LAPACKE_dpotrs(int matrix_layout, char uplo, lapack_int n,
                     lapack_int nrhs, const double *a, lapack_int lda,
                     double *b, lapack_int ldb);

__attribute__((tessera_op(
    "lapack.sposv(layout, uplo, n, nrhs, a, lda, b, ldb)"))) lapack_int
scipy_LAPACKE_sposv(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    float *a, lapack_int lda, float *b, lapack_int ldb);

__attribute__((tessera_op(
    "lapack.dposv(layout, uplo, n, nrhs, a, lda, b, ldb)"))) lapack_int
scipy_LAPACKE_dposv(int matrix_layout, char uplo, lapack_int n, lapack_int nrhs,
                    double *a, lapack_int lda, double *b, lapack_int ldb);

__attribute__((
    tessera_op(
        "lapack.strtrs(layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb)"),
    tessera_unchanged("a"))) lapack_int
scipy_LAPACKE_strtrs(int matrix_layout, char uplo, char trans, char diag,
                     lapack_int n, lapack_int nrhs, const float *a,
                     lapack_int lda, float *b, lapack_int ldb);

__attribute__((
    tessera_op(
        "lapack.dtrtrs(layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb)"),
    tessera_unchanged("a"))) lapack_int
scipy_LAPACKE_dtrtrs(int matrix_layout, char uplo, char trans, char diag,
                     lapack_int n, lapack_int nrhs, const double *a,
                     lapack_int lda, double *b, lapack_int ldb);

// ------- GPU Helpers ---------------------------------
__attribute__((pure_tessera_op("gpu.available()"))) int tessera_has_gpu(void);

__attribute__((pure_tessera_op("gpu.profitable(bytes)"))) int
is_profitable(int64_t bytes);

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

// ------- CUBLAS, level 2 ------------------------------------------------
// Same arguments as scipy_cblas_[sd]gemv, with A, X and Y on the device. Y is
// inout even when beta is 0, like C in the level-3 calls.
__attribute__((tessera_op("cublas.sgemv(layout, ta, M, N, alpha, A:dev=in, "
                          "lda, X:dev=in, incx, beta, Y:dev=inout, incy)"),
               tessera_unchanged("A", "X"))) void
tessera_cublas_sgemv(const enum CBLAS_ORDER Order,
                     const enum CBLAS_TRANSPOSE TransA, const blasint M,
                     const blasint N, const float alpha, const float *A,
                     const blasint lda, const float *X, const blasint incx,
                     const float beta, float *Y, const blasint incy);

__attribute__((tessera_op("cublas.dgemv(layout, ta, M, N, alpha, A:dev=in, "
                          "lda, X:dev=in, incx, beta, Y:dev=inout, incy)"),
               tessera_unchanged("A", "X"))) void
tessera_cublas_dgemv(const enum CBLAS_ORDER Order,
                     const enum CBLAS_TRANSPOSE TransA, const blasint M,
                     const blasint N, const double alpha, const double *A,
                     const blasint lda, const double *X, const blasint incx,
                     const double beta, double *Y, const blasint incy);

// The bytes of argument `arg` (counted from 0): A (5), X (7) or Y (10).
size_t tessera_cublas_sgemv_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const blasint M, const blasint N,
                                  const float alpha, const float *A,
                                  const blasint lda, const float *X,
                                  const blasint incx, const float beta,
                                  float *Y, const blasint incy);
size_t tessera_cublas_dgemv_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const blasint M, const blasint N,
                                  const double alpha, const double *A,
                                  const blasint lda, const double *X,
                                  const blasint incx, const double beta,
                                  double *Y, const blasint incy);

// ------- CUBLAS, the rest of level 3 ------------------------------------
// Same arguments as the CBLAS functions above, with A, B and C on the device.
// C (syrk, syr2k, symm) and B (trmm, trsm) are inout even when beta is 0: the
// copy back covers C's whole extent, so the triangle syrk and syr2k leave alone
// and any padding between columns have to be on the device to come back
// unchanged.
__attribute__((tessera_op("cublas.ssyrk(layout, uplo, trans, N, K, alpha, "
                          "A:dev=in, lda, beta, C:dev=inout, ldc)"),
               tessera_unchanged("A"))) void
tessera_cublas_ssyrk(const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
                     const enum CBLAS_TRANSPOSE Trans, const blasint N,
                     const blasint K, const float alpha, const float *A,
                     const blasint lda, const float beta, float *C,
                     const blasint ldc);

__attribute__((tessera_op("cublas.dsyrk(layout, uplo, trans, N, K, alpha, "
                          "A:dev=in, lda, beta, C:dev=inout, ldc)"),
               tessera_unchanged("A"))) void
tessera_cublas_dsyrk(const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
                     const enum CBLAS_TRANSPOSE Trans, const blasint N,
                     const blasint K, const double alpha, const double *A,
                     const blasint lda, const double beta, double *C,
                     const blasint ldc);

__attribute__((tessera_op("cublas.ssyr2k(layout, uplo, trans, N, K, alpha, "
                          "A:dev=in, lda, B:dev=in, ldb, beta, C:dev=inout, "
                          "ldc)"),
               tessera_unchanged("A", "B"))) void
tessera_cublas_ssyr2k(const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
                      const enum CBLAS_TRANSPOSE Trans, const blasint N,
                      const blasint K, const float alpha, const float *A,
                      const blasint lda, const float *B, const blasint ldb,
                      const float beta, float *C, const blasint ldc);

__attribute__((tessera_op("cublas.dsyr2k(layout, uplo, trans, N, K, alpha, "
                          "A:dev=in, lda, B:dev=in, ldb, beta, C:dev=inout, "
                          "ldc)"),
               tessera_unchanged("A", "B"))) void
tessera_cublas_dsyr2k(const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
                      const enum CBLAS_TRANSPOSE Trans, const blasint N,
                      const blasint K, const double alpha, const double *A,
                      const blasint lda, const double *B, const blasint ldb,
                      const double beta, double *C, const blasint ldc);

__attribute__((tessera_op("cublas.ssymm(layout, side, uplo, M, N, alpha, "
                          "A:dev=in, lda, B:dev=in, ldb, beta, C:dev=inout, "
                          "ldc)"),
               tessera_unchanged("A", "B"))) void
tessera_cublas_ssymm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                     const enum CBLAS_UPLO Uplo, const blasint M,
                     const blasint N, const float alpha, const float *A,
                     const blasint lda, const float *B, const blasint ldb,
                     const float beta, float *C, const blasint ldc);

__attribute__((tessera_op("cublas.dsymm(layout, side, uplo, M, N, alpha, "
                          "A:dev=in, lda, B:dev=in, ldb, beta, C:dev=inout, "
                          "ldc)"),
               tessera_unchanged("A", "B"))) void
tessera_cublas_dsymm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                     const enum CBLAS_UPLO Uplo, const blasint M,
                     const blasint N, const double alpha, const double *A,
                     const blasint lda, const double *B, const blasint ldb,
                     const double beta, double *C, const blasint ldc);

__attribute__((tessera_op("cublas.strmm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A:dev=in, lda, B:dev=inout, ldb)"),
               tessera_unchanged("A"))) void
tessera_cublas_strmm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                     const enum CBLAS_UPLO Uplo,
                     const enum CBLAS_TRANSPOSE TransA,
                     const enum CBLAS_DIAG Diag, const blasint M,
                     const blasint N, const float alpha, const float *A,
                     const blasint lda, float *B, const blasint ldb);

__attribute__((tessera_op("cublas.dtrmm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A:dev=in, lda, B:dev=inout, ldb)"),
               tessera_unchanged("A"))) void
tessera_cublas_dtrmm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                     const enum CBLAS_UPLO Uplo,
                     const enum CBLAS_TRANSPOSE TransA,
                     const enum CBLAS_DIAG Diag, const blasint M,
                     const blasint N, const double alpha, const double *A,
                     const blasint lda, double *B, const blasint ldb);

__attribute__((tessera_op("cublas.strsm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A:dev=in, lda, B:dev=inout, ldb)"),
               tessera_unchanged("A"))) void
tessera_cublas_strsm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                     const enum CBLAS_UPLO Uplo,
                     const enum CBLAS_TRANSPOSE TransA,
                     const enum CBLAS_DIAG Diag, const blasint M,
                     const blasint N, const float alpha, const float *A,
                     const blasint lda, float *B, const blasint ldb);

__attribute__((tessera_op("cublas.dtrsm(layout, side, uplo, ta, diag, M, N, "
                          "alpha, A:dev=in, lda, B:dev=inout, ldb)"),
               tessera_unchanged("A"))) void
tessera_cublas_dtrsm(const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
                     const enum CBLAS_UPLO Uplo,
                     const enum CBLAS_TRANSPOSE TransA,
                     const enum CBLAS_DIAG Diag, const blasint M,
                     const blasint N, const double alpha, const double *A,
                     const blasint lda, double *B, const blasint ldb);

// The bytes of argument `arg` (counted from 0) that each call above reads or
// writes, for tessera-gpu-offloading's copies.
size_t tessera_cublas_ssyrk_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE Trans,
                                  const blasint N, const blasint K,
                                  const float alpha, const float *A,
                                  const blasint lda, const float beta, float *C,
                                  const blasint ldc);
size_t tessera_cublas_dsyrk_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE Trans,
                                  const blasint N, const blasint K,
                                  const double alpha, const double *A,
                                  const blasint lda, const double beta,
                                  double *C, const blasint ldc);
size_t tessera_cublas_ssyr2k_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
    const enum CBLAS_TRANSPOSE Trans, const blasint N, const blasint K,
    const float alpha, const float *A, const blasint lda, const float *B,
    const blasint ldb, const float beta, float *C, const blasint ldc);
size_t tessera_cublas_dsyr2k_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
    const enum CBLAS_TRANSPOSE Trans, const blasint N, const blasint K,
    const double alpha, const double *A, const blasint lda, const double *B,
    const blasint ldb, const double beta, double *C, const blasint ldc);
size_t tessera_cublas_ssymm_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
    const enum CBLAS_UPLO Uplo, const blasint M, const blasint N,
    const float alpha, const float *A, const blasint lda, const float *B,
    const blasint ldb, const float beta, float *C, const blasint ldc);
size_t tessera_cublas_dsymm_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
    const enum CBLAS_UPLO Uplo, const blasint M, const blasint N,
    const double alpha, const double *A, const blasint lda, const double *B,
    const blasint ldb, const double beta, double *C, const blasint ldc);
size_t tessera_cublas_strmm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const float alpha,
                                  const float *A, const blasint lda, float *B,
                                  const blasint ldb);
size_t tessera_cublas_dtrmm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const double alpha,
                                  const double *A, const blasint lda, double *B,
                                  const blasint ldb);
size_t tessera_cublas_strsm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const float alpha,
                                  const float *A, const blasint lda, float *B,
                                  const blasint ldb);
size_t tessera_cublas_dtrsm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const double alpha,
                                  const double *A, const blasint lda, double *B,
                                  const blasint ldb);

// ------- CUSOLVER -------------------------------------
// Same arguments and the same info as the LAPACKE functions above, with the
// arrays on the device. tessera_gpu.c says how each one maps onto cuSOLVER.
__attribute__((tessera_op(
    "cusolver.sgetrf(layout, m, n, a:dev=inout, lda, ipiv:dev=out)")))
lapack_int
tessera_cusolver_sgetrf(int matrix_layout, lapack_int m, lapack_int n, float *a,
                        lapack_int lda, lapack_int *ipiv);

__attribute__((tessera_op(
    "cusolver.dgetrf(layout, m, n, a:dev=inout, lda, ipiv:dev=out)")))
lapack_int
tessera_cusolver_dgetrf(int matrix_layout, lapack_int m, lapack_int n,
                        double *a, lapack_int lda, lapack_int *ipiv);

__attribute__((tessera_op("cusolver.sgetrs(layout, trans, n, nrhs, a:dev=in, "
                          "lda, ipiv:dev=in, b:dev=inout, ldb)"),
               tessera_unchanged("a", "ipiv"))) lapack_int
tessera_cusolver_sgetrs(int matrix_layout, char trans, lapack_int n,
                        lapack_int nrhs, const float *a, lapack_int lda,
                        const lapack_int *ipiv, float *b, lapack_int ldb);

__attribute__((tessera_op("cusolver.dgetrs(layout, trans, n, nrhs, a:dev=in, "
                          "lda, ipiv:dev=in, b:dev=inout, ldb)"),
               tessera_unchanged("a", "ipiv"))) lapack_int
tessera_cusolver_dgetrs(int matrix_layout, char trans, lapack_int n,
                        lapack_int nrhs, const double *a, lapack_int lda,
                        const lapack_int *ipiv, double *b, lapack_int ldb);

__attribute__((tessera_op("cusolver.sgesv(layout, n, nrhs, a:dev=inout, lda, "
                          "ipiv:dev=out, b:dev=inout, ldb)"))) lapack_int
tessera_cusolver_sgesv(int matrix_layout, lapack_int n, lapack_int nrhs,
                       float *a, lapack_int lda, lapack_int *ipiv, float *b,
                       lapack_int ldb);

__attribute__((tessera_op("cusolver.dgesv(layout, n, nrhs, a:dev=inout, lda, "
                          "ipiv:dev=out, b:dev=inout, ldb)"))) lapack_int
tessera_cusolver_dgesv(int matrix_layout, lapack_int n, lapack_int nrhs,
                       double *a, lapack_int lda, lapack_int *ipiv, double *b,
                       lapack_int ldb);

__attribute__((tessera_op(
    "cusolver.spotrf(layout, uplo, n, a:dev=inout, lda)"))) lapack_int
tessera_cusolver_spotrf(int matrix_layout, char uplo, lapack_int n, float *a,
                        lapack_int lda);

__attribute__((tessera_op(
    "cusolver.dpotrf(layout, uplo, n, a:dev=inout, lda)"))) lapack_int
tessera_cusolver_dpotrf(int matrix_layout, char uplo, lapack_int n, double *a,
                        lapack_int lda);

__attribute__((tessera_op("cusolver.spotrs(layout, uplo, n, nrhs, a:dev=in, "
                          "lda, b:dev=inout, ldb)"),
               tessera_unchanged("a"))) lapack_int
tessera_cusolver_spotrs(int matrix_layout, char uplo, lapack_int n,
                        lapack_int nrhs, const float *a, lapack_int lda,
                        float *b, lapack_int ldb);

__attribute__((tessera_op("cusolver.dpotrs(layout, uplo, n, nrhs, a:dev=in, "
                          "lda, b:dev=inout, ldb)"),
               tessera_unchanged("a"))) lapack_int
tessera_cusolver_dpotrs(int matrix_layout, char uplo, lapack_int n,
                        lapack_int nrhs, const double *a, lapack_int lda,
                        double *b, lapack_int ldb);

__attribute__((tessera_op("cusolver.sposv(layout, uplo, n, nrhs, a:dev=inout, "
                          "lda, b:dev=inout, ldb)"))) lapack_int
tessera_cusolver_sposv(int matrix_layout, char uplo, lapack_int n,
                       lapack_int nrhs, float *a, lapack_int lda, float *b,
                       lapack_int ldb);

__attribute__((tessera_op("cusolver.dposv(layout, uplo, n, nrhs, a:dev=inout, "
                          "lda, b:dev=inout, ldb)"))) lapack_int
tessera_cusolver_dposv(int matrix_layout, char uplo, lapack_int n,
                       lapack_int nrhs, double *a, lapack_int lda, double *b,
                       lapack_int ldb);

__attribute__((tessera_op("cusolver.strtrs(layout, uplo, trans, diag, n, nrhs, "
                          "a:dev=in, lda, b:dev=inout, ldb)"),
               tessera_unchanged("a"))) lapack_int
tessera_cusolver_strtrs(int matrix_layout, char uplo, char trans, char diag,
                        lapack_int n, lapack_int nrhs, const float *a,
                        lapack_int lda, float *b, lapack_int ldb);

__attribute__((tessera_op("cusolver.dtrtrs(layout, uplo, trans, diag, n, nrhs, "
                          "a:dev=in, lda, b:dev=inout, ldb)"),
               tessera_unchanged("a"))) lapack_int
tessera_cusolver_dtrtrs(int matrix_layout, char uplo, char trans, char diag,
                        lapack_int n, lapack_int nrhs, const double *a,
                        lapack_int lda, double *b, lapack_int ldb);

// The bytes of argument `arg` (counted from 0) that each call above reads or
// writes, for tessera-gpu-offloading's copies.
size_t tessera_cusolver_sgetrf_bytes(int arg, int matrix_layout, lapack_int m,
                                     lapack_int n, float *a, lapack_int lda,
                                     lapack_int *ipiv);
size_t tessera_cusolver_dgetrf_bytes(int arg, int matrix_layout, lapack_int m,
                                     lapack_int n, double *a, lapack_int lda,
                                     lapack_int *ipiv);
size_t tessera_cusolver_sgetrs_bytes(int arg, int matrix_layout, char trans,
                                     lapack_int n, lapack_int nrhs,
                                     const float *a, lapack_int lda,
                                     const lapack_int *ipiv, float *b,
                                     lapack_int ldb);
size_t tessera_cusolver_dgetrs_bytes(int arg, int matrix_layout, char trans,
                                     lapack_int n, lapack_int nrhs,
                                     const double *a, lapack_int lda,
                                     const lapack_int *ipiv, double *b,
                                     lapack_int ldb);
size_t tessera_cusolver_sgesv_bytes(int arg, int matrix_layout, lapack_int n,
                                    lapack_int nrhs, float *a, lapack_int lda,
                                    lapack_int *ipiv, float *b, lapack_int ldb);
size_t tessera_cusolver_dgesv_bytes(int arg, int matrix_layout, lapack_int n,
                                    lapack_int nrhs, double *a, lapack_int lda,
                                    lapack_int *ipiv, double *b,
                                    lapack_int ldb);
size_t tessera_cusolver_spotrf_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, float *a, lapack_int lda);
size_t tessera_cusolver_dpotrf_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, double *a, lapack_int lda);
size_t tessera_cusolver_spotrs_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, lapack_int nrhs,
                                     const float *a, lapack_int lda, float *b,
                                     lapack_int ldb);
size_t tessera_cusolver_dpotrs_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, lapack_int nrhs,
                                     const double *a, lapack_int lda, double *b,
                                     lapack_int ldb);
size_t tessera_cusolver_sposv_bytes(int arg, int matrix_layout, char uplo,
                                    lapack_int n, lapack_int nrhs, float *a,
                                    lapack_int lda, float *b, lapack_int ldb);
size_t tessera_cusolver_dposv_bytes(int arg, int matrix_layout, char uplo,
                                    lapack_int n, lapack_int nrhs, double *a,
                                    lapack_int lda, double *b, lapack_int ldb);
size_t tessera_cusolver_strtrs_bytes(int arg, int matrix_layout, char uplo,
                                     char trans, char diag, lapack_int n,
                                     lapack_int nrhs, const float *a,
                                     lapack_int lda, float *b, lapack_int ldb);
size_t tessera_cusolver_dtrtrs_bytes(int arg, int matrix_layout, char uplo,
                                     char trans, char diag, lapack_int n,
                                     lapack_int nrhs, const double *a,
                                     lapack_int lda, double *b, lapack_int ldb);

// --------------- Optimization rules -------------------------------------
#pragma optimize                                                               \
    "if gpu.available(), blas.sgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.sgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.dgemm(layout, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.sgemv(layout, ta, M, N, alpha, A, lda, X, incx, beta, Y, incy) -> cublas.sgemv(layout, ta, M, N, alpha, A, lda, X, incx, beta, Y, incy)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dgemv(layout, ta, M, N, alpha, A, lda, X, incx, beta, Y, incy) -> cublas.dgemv(layout, ta, M, N, alpha, A, lda, X, incx, beta, Y, incy)"

#pragma optimize                                                               \
    "if gpu.available(), blas.ssyrk(layout, uplo, trans, N, K, alpha, A, lda, beta, C, ldc) -> cublas.ssyrk(layout, uplo, trans, N, K, alpha, A, lda, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dsyrk(layout, uplo, trans, N, K, alpha, A, lda, beta, C, ldc) -> cublas.dsyrk(layout, uplo, trans, N, K, alpha, A, lda, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.ssyr2k(layout, uplo, trans, N, K, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.ssyr2k(layout, uplo, trans, N, K, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dsyr2k(layout, uplo, trans, N, K, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.dsyr2k(layout, uplo, trans, N, K, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.ssymm(layout, side, uplo, M, N, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.ssymm(layout, side, uplo, M, N, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dsymm(layout, side, uplo, M, N, alpha, A, lda, B, ldb, beta, C, ldc) -> cublas.dsymm(layout, side, uplo, M, N, alpha, A, lda, B, ldb, beta, C, ldc)"

#pragma optimize                                                               \
    "if gpu.available(), blas.strmm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb) -> cublas.strmm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dtrmm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb) -> cublas.dtrmm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), blas.strsm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb) -> cublas.strsm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), blas.dtrsm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb) -> cublas.dtrsm(layout, side, uplo, ta, diag, M, N, alpha, A, lda, B, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.sgetrf(layout, m, n, a, lda, ipiv) -> cusolver.sgetrf(layout, m, n, a, lda, ipiv)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dgetrf(layout, m, n, a, lda, ipiv) -> cusolver.dgetrf(layout, m, n, a, lda, ipiv)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.sgetrs(layout, trans, n, nrhs, a, lda, ipiv, b, ldb) -> cusolver.sgetrs(layout, trans, n, nrhs, a, lda, ipiv, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dgetrs(layout, trans, n, nrhs, a, lda, ipiv, b, ldb) -> cusolver.dgetrs(layout, trans, n, nrhs, a, lda, ipiv, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.sgesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> cusolver.sgesv(layout, n, nrhs, a, lda, ipiv, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> cusolver.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.spotrf(layout, uplo, n, a, lda) -> cusolver.spotrf(layout, uplo, n, a, lda)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dpotrf(layout, uplo, n, a, lda) -> cusolver.dpotrf(layout, uplo, n, a, lda)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.spotrs(layout, uplo, n, nrhs, a, lda, b, ldb) -> cusolver.spotrs(layout, uplo, n, nrhs, a, lda, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dpotrs(layout, uplo, n, nrhs, a, lda, b, ldb) -> cusolver.dpotrs(layout, uplo, n, nrhs, a, lda, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.sposv(layout, uplo, n, nrhs, a, lda, b, ldb) -> cusolver.sposv(layout, uplo, n, nrhs, a, lda, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dposv(layout, uplo, n, nrhs, a, lda, b, ldb) -> cusolver.dposv(layout, uplo, n, nrhs, a, lda, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.strtrs(layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb) -> cusolver.strtrs(layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb)"

#pragma optimize                                                               \
    "if gpu.available(), lapack.dtrtrs(layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb) -> cusolver.dtrtrs(layout, uplo, trans, diag, n, nrhs, a, lda, b, ldb)"

#endif // TESSERA_GPU_H