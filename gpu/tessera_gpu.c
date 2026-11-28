#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cblas.h>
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
                deviceCount > 0 && 
                cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS;
    }
    return state;
}

void* tessera_to_device(const void *host, size_t bytes) {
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
                          const enum CBLAS_TRANSPOSE TransA, const enum CBLAS_TRANSPOSE TransB, 
                          const blasint M, const blasint N, const blasint K,
                          const float alpha, const float *A, const blasint lda,
                          const float *B, const blasint ldb, const float beta, float *C, const blasint ldc) {
    cublasStatus_t s;
    if (Order == CblasColMajor)
        s = cublasSgemm(handle, to_cublas_op(TransA), to_cublas_op(TransB),
                        M, N, K, &alpha, A, lda, B, ldb, &beta, C, ldc);
    else
        s = cublasSgemm(handle, to_cublas_op(TransB), to_cublas_op(TransA),
                        N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc);
    if (s != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "tessera: cublasSgemm failed (%d)\n", (int)s);
        abort();
    }
}

void tessera_cublas_dgemm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_TRANSPOSE TransA, const enum CBLAS_TRANSPOSE TransB,
                          const blasint M, const blasint N, const blasint K,
                          const double alpha, const double *A, const blasint lda,
                          const double *B, const blasint ldb, const double beta, double *C, const blasint ldc) {
    cublasStatus_t s;
    if (Order == CblasColMajor)
        s = cublasDgemm(handle, to_cublas_op(TransA), to_cublas_op(TransB),
                        M, N, K, &alpha, A, lda, B, ldb, &beta, C, ldc);
    else
        s = cublasDgemm(handle, to_cublas_op(TransB), to_cublas_op(TransA),
                        N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc);
    if (s != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "tessera: cublasDgemm failed (%d)\n", (int)s);
        abort();
    }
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