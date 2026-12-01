#include <cblas.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// When building, use -I$CUDA_HOME/include with CUDA_HOME = /usr/local/cuda
// Link with -lcublas -lcudart

static cublasHandle_t handle;

int tessera_has_gpu(void) {
  static int state = -1; // -1 unknown, 0 no, 1 yes
  if (state < 0) {
    int deviceCount = 0;
    state = cudaGetDeviceCount(&deviceCount) == cudaSuccess &&
            deviceCount > 0 && cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS;
  }
  return state;
}

void *tessera_to_device(const void *host, size_t bytes) {
  if (bytes == 0)
    return NULL;
  void *dev;
  if (cudaMalloc(&dev, bytes) != cudaSuccess) {
    fprintf(stderr, "tessera: cudaMalloc of %zu bytes failed\n", bytes);
    abort();
  }
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

void tessera_from_device(void *host, const void *dev, size_t bytes) {
  if (bytes != 0)
    cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost);
}

void tessera_free_device(void *dev) {
  if (dev)
    cudaFree(dev);
}

// ============================= CUBLAS ======================================

static cublasOperation_t to_cublas_op(enum CBLAS_TRANSPOSE t) {
  switch (t) {
  case CblasTrans:
    return CUBLAS_OP_T;
  case CblasConjTrans:
    return CUBLAS_OP_C;
  default:
    return CUBLAS_OP_N;
  }
}

void tessera_cublas_sgemm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_TRANSPOSE TransA,
                          const enum CBLAS_TRANSPOSE TransB, const blasint M,
                          const blasint N, const blasint K, const float alpha,
                          const float *A, const blasint lda, const float *B,
                          const blasint ldb, const float beta, float *C,
                          const blasint ldc) {
  cublasStatus_t s;
  if (Order == CblasColMajor)
    s = cublasSgemm(handle, to_cublas_op(TransA), to_cublas_op(TransB), M, N, K,
                    &alpha, A, lda, B, ldb, &beta, C, ldc);
  else
    s = cublasSgemm(handle, to_cublas_op(TransB), to_cublas_op(TransA), N, M, K,
                    &alpha, B, ldb, A, lda, &beta, C, ldc);
  if (s != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "tessera: cublasSgemm failed (%d)\n", (int)s);
    abort();
  }
}

void tessera_cublas_dgemm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_TRANSPOSE TransA,
                          const enum CBLAS_TRANSPOSE TransB, const blasint M,
                          const blasint N, const blasint K, const double alpha,
                          const double *A, const blasint lda, const double *B,
                          const blasint ldb, const double beta, double *C,
                          const blasint ldc) {
  cublasStatus_t s;
  if (Order == CblasColMajor)
    s = cublasDgemm(handle, to_cublas_op(TransA), to_cublas_op(TransB), M, N, K,
                    &alpha, A, lda, B, ldb, &beta, C, ldc);
  else
    s = cublasDgemm(handle, to_cublas_op(TransB), to_cublas_op(TransA), N, M, K,
                    &alpha, B, ldb, A, lda, &beta, C, ldc);
  if (s != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "tessera: cublasDgemm failed (%d)\n", (int)s);
    abort();
  }
}

static size_t tessera_matrix_bytes(enum CBLAS_ORDER order,
                                   enum CBLAS_TRANSPOSE trans, blasint rows,
                                   blasint cols, blasint ld, size_t elem) {
  if (rows <= 0 || cols <= 0)
    return 0; // cuBLAS touches nothing.
  if (trans == CblasTrans || trans == CblasConjTrans) {
    blasint tmp = rows;
    rows = cols;
    cols = tmp;
  }
  blasint nlines = order == CblasColMajor ? cols : rows;
  blasint len = order == CblasColMajor ? rows : cols;
  return ((size_t)(nlines - 1) * ld + len) * elem;
}

size_t tessera_cublas_sgemm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_TRANSPOSE TransB,
                                  const blasint M, const blasint N,
                                  const blasint K, const float alpha,
                                  const float *A, const blasint lda,
                                  const float *B, const blasint ldb,
                                  const float beta, float *C,
                                  const blasint ldc) {
  switch (arg) {
  case 7: // A: op(A) is M x K.
    return tessera_matrix_bytes(Order, TransA, M, K, lda, sizeof(float));
  case 9: // B: op(B) is K x N.
    return tessera_matrix_bytes(Order, TransB, K, N, ldb, sizeof(float));
  case 12: // C: M x N.
    return tessera_matrix_bytes(Order, CblasNoTrans, M, N, ldc, sizeof(float));
  }
  fprintf(stderr, "tessera_cublas_sgemm_bytes: no size for argument %d\n",
          arg);
  abort();
}

// The bytes of tessera_cublas_dgemm's argument `arg` that the call reads or
// writes. `arg` counts from 0, as in the annotation.
size_t tessera_cublas_dgemm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_TRANSPOSE TransB,
                                  const blasint M, const blasint N,
                                  const blasint K, const double alpha,
                                  const double *A, const blasint lda,
                                  const double *B, const blasint ldb,
                                  const double beta, double *C,
                                  const blasint ldc) {
  switch (arg) {
  case 7: // A: op(A) is M x K.
    return tessera_matrix_bytes(Order, TransA, M, K, lda, sizeof(double));
  case 9: // B: op(B) is K x N.
    return tessera_matrix_bytes(Order, TransB, K, N, ldb, sizeof(double));
  case 12: // C: M x N.
    return tessera_matrix_bytes(Order, CblasNoTrans, M, N, ldc,
                                sizeof(double));
  }
  fprintf(stderr, "tessera_cublas_dgemm_bytes: no size for argument %d\n",
          arg);
  abort();
}

bool dgemm_is_profitable(const void *host, size_t bytes) {
  return (bytes > 200); // if more than 200 bytes -> we should pay the cost of copying
}
/*
cublasStatus_t cublasCgemm(cublasHandle_t handle,
                           cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k,
                           const cuComplex *alpha,
                           const cuComplex *A, int lda,
                           const cuComplex *B, int ldb,
                           const cuComplex *beta,
                           cuComplex *C, int ldc)

cublasStatus_t cublasZgemm(cublasHandle_t handle,
                           cublasOperation_t transa, cublasOperation_t transb,
                           int m, int n, int k,
                           const cuDoubleComplex *alpha,
                           const cuDoubleComplex *A, int lda,
                           const cuDoubleComplex *B, int ldb,
                           const cuDoubleComplex *beta,
                           cuDoubleComplex *C, int ldc)
*/