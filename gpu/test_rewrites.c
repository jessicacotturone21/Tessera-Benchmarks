// One call to each CPU routine tessera_gpu.h has a GPU rule for, each in its
// own function named after the op. ./test_rewrites.sh compiles this through
// the Tessera pipeline (no linking, no GPU needed) and checks that every
// function's call was rewritten to the matching tessera_cublas_* or
// tessera_cusolver_* wrapper, and that every rule in tessera_gpu.h has a
// function here.
#include "tessera_gpu.h"

#define ROW CblasRowMajor
#define COL CblasColMajor

// -------- BLAS -> cuBLAS --------------------------------------------------

void sgemm(int n, float *A, float *B, float *C) {
  scipy_cblas_sgemm(ROW, CblasNoTrans, CblasNoTrans, n, n, n, 1, A, n, B, n, 0,
                    C, n);
}
void dgemm(int n, double *A, double *B, double *C) {
  scipy_cblas_dgemm(ROW, CblasNoTrans, CblasNoTrans, n, n, n, 1, A, n, B, n, 0,
                    C, n);
}

void sgemv(int n, float *A, float *x, float *y) {
  scipy_cblas_sgemv(ROW, CblasNoTrans, n, n, 1, A, n, x, 1, 0, y, 1);
}
void dgemv(int n, double *A, double *x, double *y) {
  scipy_cblas_dgemv(ROW, CblasNoTrans, n, n, 1, A, n, x, 1, 0, y, 1);
}

void ssyrk(int n, float *A, float *C) {
  scipy_cblas_ssyrk(ROW, CblasUpper, CblasNoTrans, n, n, 1, A, n, 0, C, n);
}
void dsyrk(int n, double *A, double *C) {
  scipy_cblas_dsyrk(ROW, CblasUpper, CblasNoTrans, n, n, 1, A, n, 0, C, n);
}

void ssyr2k(int n, float *A, float *B, float *C) {
  scipy_cblas_ssyr2k(ROW, CblasUpper, CblasNoTrans, n, n, 1, A, n, B, n, 0, C,
                     n);
}
void dsyr2k(int n, double *A, double *B, double *C) {
  scipy_cblas_dsyr2k(ROW, CblasUpper, CblasNoTrans, n, n, 1, A, n, B, n, 0, C,
                     n);
}

void ssymm(int n, float *A, float *B, float *C) {
  scipy_cblas_ssymm(ROW, CblasLeft, CblasUpper, n, n, 1, A, n, B, n, 0, C, n);
}
void dsymm(int n, double *A, double *B, double *C) {
  scipy_cblas_dsymm(ROW, CblasLeft, CblasUpper, n, n, 1, A, n, B, n, 0, C, n);
}

void strmm(int n, float *A, float *B) {
  scipy_cblas_strmm(ROW, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n,
                    n, 1, A, n, B, n);
}
void dtrmm(int n, double *A, double *B) {
  scipy_cblas_dtrmm(ROW, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n,
                    n, 1, A, n, B, n);
}

void strsm(int n, float *A, float *B) {
  scipy_cblas_strsm(ROW, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n,
                    n, 1, A, n, B, n);
}
void dtrsm(int n, double *A, double *B) {
  scipy_cblas_dtrsm(ROW, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit, n,
                    n, 1, A, n, B, n);
}

// -------- LAPACK -> cuSOLVER ----------------------------------------------

int sgetrf(int n, float *A, int *ipiv) {
  return scipy_LAPACKE_sgetrf(LAPACK_ROW_MAJOR, n, n, A, n, ipiv);
}
int dgetrf(int n, double *A, int *ipiv) {
  return scipy_LAPACKE_dgetrf(LAPACK_ROW_MAJOR, n, n, A, n, ipiv);
}

int sgetrs(int n, float *A, int *ipiv, float *b) {
  return scipy_LAPACKE_sgetrs(LAPACK_ROW_MAJOR, 'N', n, 1, A, n, ipiv, b, 1);
}
int dgetrs(int n, double *A, int *ipiv, double *b) {
  return scipy_LAPACKE_dgetrs(LAPACK_ROW_MAJOR, 'N', n, 1, A, n, ipiv, b, 1);
}

int sgesv(int n, float *A, int *ipiv, float *b) {
  return scipy_LAPACKE_sgesv(LAPACK_ROW_MAJOR, n, 1, A, n, ipiv, b, 1);
}
int dgesv(int n, double *A, int *ipiv, double *b) {
  return scipy_LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, A, n, ipiv, b, 1);
}

int spotrf(int n, float *A) {
  return scipy_LAPACKE_spotrf(LAPACK_ROW_MAJOR, 'U', n, A, n);
}
int dpotrf(int n, double *A) {
  return scipy_LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'U', n, A, n);
}

int spotrs(int n, float *A, float *b) {
  return scipy_LAPACKE_spotrs(LAPACK_ROW_MAJOR, 'U', n, 1, A, n, b, 1);
}
int dpotrs(int n, double *A, double *b) {
  return scipy_LAPACKE_dpotrs(LAPACK_ROW_MAJOR, 'U', n, 1, A, n, b, 1);
}

int sposv(int n, float *A, float *b) {
  return scipy_LAPACKE_sposv(LAPACK_ROW_MAJOR, 'U', n, 1, A, n, b, 1);
}
int dposv(int n, double *A, double *b) {
  return scipy_LAPACKE_dposv(LAPACK_ROW_MAJOR, 'U', n, 1, A, n, b, 1);
}

int strtrs(int n, float *A, float *b) {
  return scipy_LAPACKE_strtrs(LAPACK_ROW_MAJOR, 'U', 'N', 'N', n, 1, A, n, b,
                              1);
}
int dtrtrs(int n, double *A, double *b) {
  return scipy_LAPACKE_dtrtrs(LAPACK_ROW_MAJOR, 'U', 'N', 'N', n, 1, A, n, b,
                              1);
}
