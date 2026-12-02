#include <cblas.h>
#include <ctype.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <lapacke.h>
#include <stdio.h>
#include <stdlib.h>

// When building, use -I$CUDA_HOME/include with CUDA_HOME = /usr/local/cuda
// Link with -lcusolver -lcublas -lcudart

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

int is_profitable(int64_t bytes) {
  return (bytes >
          200); // if more than 200 bytes -> we should pay the cost of copying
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

// ============================ CUBLAS, level 2 ==============================
//
// gemv: a row-major M x N matrix is the column-major storage of its N x M
// transpose, so a row-major call is the column-major call with M and N swapped
// and the other transpose. X and Y are vectors either way. Negative increments
// mean the same in cuBLAS as in BLAS, from the pointer to the lowest address.

static cublasOperation_t gemv_op(enum CBLAS_ORDER order,
                                 enum CBLAS_TRANSPOSE t) {
  int trans = t != CblasNoTrans; // real data: ConjTrans is Trans
  return trans != (order == CblasRowMajor) ? CUBLAS_OP_T : CUBLAS_OP_N;
}

void tessera_cublas_sgemv(const enum CBLAS_ORDER Order,
                          const enum CBLAS_TRANSPOSE TransA, const blasint M,
                          const blasint N, const float alpha, const float *A,
                          const blasint lda, const float *X, const blasint incx,
                          const float beta, float *Y, const blasint incy) {
  int row = Order == CblasRowMajor;
  cublasStatus_t s =
      cublasSgemv(handle, gemv_op(Order, TransA), row ? N : M, row ? M : N,
                  &alpha, A, lda, X, incx, &beta, Y, incy);
  if (s != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "tessera: cublasSgemv failed (%d)\n", (int)s);
    abort();
  }
}

void tessera_cublas_dgemv(const enum CBLAS_ORDER Order,
                          const enum CBLAS_TRANSPOSE TransA, const blasint M,
                          const blasint N, const double alpha, const double *A,
                          const blasint lda, const double *X,
                          const blasint incx, const double beta, double *Y,
                          const blasint incy) {
  int row = Order == CblasRowMajor;
  cublasStatus_t s =
      cublasDgemv(handle, gemv_op(Order, TransA), row ? N : M, row ? M : N,
                  &alpha, A, lda, X, incx, &beta, Y, incy);
  if (s != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "tessera: cublasDgemv failed (%d)\n", (int)s);
    abort();
  }
}

// The bytes a vector of len elements at stride inc spans.
static size_t tessera_vector_bytes(blasint len, blasint inc, size_t elem) {
  if (len <= 0)
    return 0;
  size_t step = inc < 0 ? (size_t) - (long)inc : (size_t)inc;
  return ((size_t)(len - 1) * step + 1) * elem;
}

// A is M x N whatever the transpose; op(A) x reads N elements of X and writes
// M of Y without it, the other way round with it.
static size_t gemv_bytes(const char *fn, int arg, enum CBLAS_ORDER order,
                         enum CBLAS_TRANSPOSE trans, blasint m, blasint n,
                         blasint lda, blasint incx, blasint incy, size_t elem) {
  int t = trans != CblasNoTrans;
  switch (arg) {
  case 5: // A
    return tessera_matrix_bytes(order, CblasNoTrans, m, n, lda, elem);
  case 7: // X
    return (m <= 0 || n <= 0) ? 0 : tessera_vector_bytes(t ? m : n, incx, elem);
  case 10: // Y
    return tessera_vector_bytes(t ? n : m, incy, elem);
  }
  fprintf(stderr, "%s: no size for argument %d\n", fn, arg);
  abort();
}

size_t tessera_cublas_sgemv_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const blasint M, const blasint N,
                                  const float alpha, const float *A,
                                  const blasint lda, const float *X,
                                  const blasint incx, const float beta,
                                  float *Y, const blasint incy) {
  return gemv_bytes("tessera_cublas_sgemv_bytes", arg, Order, TransA, M, N, lda,
                    incx, incy, sizeof(float));
}

size_t tessera_cublas_dgemv_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const blasint M, const blasint N,
                                  const double alpha, const double *A,
                                  const blasint lda, const double *X,
                                  const blasint incx, const double beta,
                                  double *Y, const blasint incy) {
  return gemv_bytes("tessera_cublas_dgemv_bytes", arg, Order, TransA, M, N, lda,
                    incx, incy, sizeof(double));
}

// ======================= CUBLAS, the rest of level 3 =======================
//
// cuBLAS is column-major only. A row-major matrix is the column-major storage
// of its transpose, so a row-major call becomes the column-major call on the
// transposes, as the reference CBLAS does it:
//
//   syrk, syr2k  C = A A^T turns into C^T = (A^T)^T A^T: the other triangle
//                and the other transpose; N and K stay.
//   symm         C = A B turns into C^T = B^T A^T: the other side and the
//                other triangle, with M and N swapped.
//   trmm, trsm   op(A) B turns into B^T op(A)^T: the other side and the other
//                triangle, with M and N swapped; op and diag stay.

static void check(cublasStatus_t s, const char *name) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "tessera: %s failed (%d)\n", name, (int)s);
    abort();
  }
}

static cublasFillMode_t to_cublas_fill(enum CBLAS_UPLO uplo, int flip) {
  return (uplo == CblasUpper) != flip ? CUBLAS_FILL_MODE_UPPER
                                      : CUBLAS_FILL_MODE_LOWER;
}

static cublasSideMode_t to_cublas_side(enum CBLAS_SIDE side, int flip) {
  return (side == CblasLeft) != flip ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT;
}

static cublasDiagType_t to_cublas_diag(enum CBLAS_DIAG diag) {
  return diag == CblasUnit ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
}

// syrk and syr2k on real data take only N or T; ConjTrans means T.
static cublasOperation_t to_cublas_real_op(enum CBLAS_TRANSPOSE t, int flip) {
  return (t == CblasNoTrans) != flip ? CUBLAS_OP_N : CUBLAS_OP_T;
}

// The column-major uplo and trans of a syrk or syr2k.
struct rank_k_args {
  cublasFillMode_t uplo;
  cublasOperation_t trans;
};

static struct rank_k_args rank_k_args(enum CBLAS_ORDER order,
                                      enum CBLAS_UPLO uplo,
                                      enum CBLAS_TRANSPOSE trans) {
  int row = order == CblasRowMajor;
  return (struct rank_k_args){to_cublas_fill(uplo, row),
                              to_cublas_real_op(trans, row)};
}

// The column-major side, uplo, m and n of a symm, trmm or trsm.
struct sided_args {
  cublasSideMode_t side;
  cublasFillMode_t uplo;
  int m, n;
};

static struct sided_args sided_args(enum CBLAS_ORDER order,
                                    enum CBLAS_SIDE side, enum CBLAS_UPLO uplo,
                                    blasint m, blasint n) {
  int row = order == CblasRowMajor;
  return (struct sided_args){to_cublas_side(side, row),
                             to_cublas_fill(uplo, row), row ? n : m,
                             row ? m : n};
}

void tessera_cublas_ssyrk(const enum CBLAS_ORDER Order,
                          const enum CBLAS_UPLO Uplo,
                          const enum CBLAS_TRANSPOSE Trans, const blasint N,
                          const blasint K, const float alpha, const float *A,
                          const blasint lda, const float beta, float *C,
                          const blasint ldc) {
  struct rank_k_args a = rank_k_args(Order, Uplo, Trans);
  check(
      cublasSsyrk(handle, a.uplo, a.trans, N, K, &alpha, A, lda, &beta, C, ldc),
      "cublasSsyrk");
}

void tessera_cublas_dsyrk(const enum CBLAS_ORDER Order,
                          const enum CBLAS_UPLO Uplo,
                          const enum CBLAS_TRANSPOSE Trans, const blasint N,
                          const blasint K, const double alpha, const double *A,
                          const blasint lda, const double beta, double *C,
                          const blasint ldc) {
  struct rank_k_args a = rank_k_args(Order, Uplo, Trans);
  check(
      cublasDsyrk(handle, a.uplo, a.trans, N, K, &alpha, A, lda, &beta, C, ldc),
      "cublasDsyrk");
}

void tessera_cublas_ssyr2k(const enum CBLAS_ORDER Order,
                           const enum CBLAS_UPLO Uplo,
                           const enum CBLAS_TRANSPOSE Trans, const blasint N,
                           const blasint K, const float alpha, const float *A,
                           const blasint lda, const float *B, const blasint ldb,
                           const float beta, float *C, const blasint ldc) {
  struct rank_k_args a = rank_k_args(Order, Uplo, Trans);
  check(cublasSsyr2k(handle, a.uplo, a.trans, N, K, &alpha, A, lda, B, ldb,
                     &beta, C, ldc),
        "cublasSsyr2k");
}

void tessera_cublas_dsyr2k(const enum CBLAS_ORDER Order,
                           const enum CBLAS_UPLO Uplo,
                           const enum CBLAS_TRANSPOSE Trans, const blasint N,
                           const blasint K, const double alpha, const double *A,
                           const blasint lda, const double *B,
                           const blasint ldb, const double beta, double *C,
                           const blasint ldc) {
  struct rank_k_args a = rank_k_args(Order, Uplo, Trans);
  check(cublasDsyr2k(handle, a.uplo, a.trans, N, K, &alpha, A, lda, B, ldb,
                     &beta, C, ldc),
        "cublasDsyr2k");
}

void tessera_cublas_ssymm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_SIDE Side,
                          const enum CBLAS_UPLO Uplo, const blasint M,
                          const blasint N, const float alpha, const float *A,
                          const blasint lda, const float *B, const blasint ldb,
                          const float beta, float *C, const blasint ldc) {
  struct sided_args a = sided_args(Order, Side, Uplo, M, N);
  check(cublasSsymm(handle, a.side, a.uplo, a.m, a.n, &alpha, A, lda, B, ldb,
                    &beta, C, ldc),
        "cublasSsymm");
}

void tessera_cublas_dsymm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_SIDE Side,
                          const enum CBLAS_UPLO Uplo, const blasint M,
                          const blasint N, const double alpha, const double *A,
                          const blasint lda, const double *B, const blasint ldb,
                          const double beta, double *C, const blasint ldc) {
  struct sided_args a = sided_args(Order, Side, Uplo, M, N);
  check(cublasDsymm(handle, a.side, a.uplo, a.m, a.n, &alpha, A, lda, B, ldb,
                    &beta, C, ldc),
        "cublasDsymm");
}

// cuBLAS's trmm writes op(A) B into a separate C; passing B as C makes it in
// place, as CBLAS's is.
void tessera_cublas_strmm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_SIDE Side,
                          const enum CBLAS_UPLO Uplo,
                          const enum CBLAS_TRANSPOSE TransA,
                          const enum CBLAS_DIAG Diag, const blasint M,
                          const blasint N, const float alpha, const float *A,
                          const blasint lda, float *B, const blasint ldb) {
  struct sided_args a = sided_args(Order, Side, Uplo, M, N);
  check(cublasStrmm(handle, a.side, a.uplo, to_cublas_op(TransA),
                    to_cublas_diag(Diag), a.m, a.n, &alpha, A, lda, B, ldb, B,
                    ldb),
        "cublasStrmm");
}

void tessera_cublas_dtrmm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_SIDE Side,
                          const enum CBLAS_UPLO Uplo,
                          const enum CBLAS_TRANSPOSE TransA,
                          const enum CBLAS_DIAG Diag, const blasint M,
                          const blasint N, const double alpha, const double *A,
                          const blasint lda, double *B, const blasint ldb) {
  struct sided_args a = sided_args(Order, Side, Uplo, M, N);
  check(cublasDtrmm(handle, a.side, a.uplo, to_cublas_op(TransA),
                    to_cublas_diag(Diag), a.m, a.n, &alpha, A, lda, B, ldb, B,
                    ldb),
        "cublasDtrmm");
}

void tessera_cublas_strsm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_SIDE Side,
                          const enum CBLAS_UPLO Uplo,
                          const enum CBLAS_TRANSPOSE TransA,
                          const enum CBLAS_DIAG Diag, const blasint M,
                          const blasint N, const float alpha, const float *A,
                          const blasint lda, float *B, const blasint ldb) {
  struct sided_args a = sided_args(Order, Side, Uplo, M, N);
  check(cublasStrsm(handle, a.side, a.uplo, to_cublas_op(TransA),
                    to_cublas_diag(Diag), a.m, a.n, &alpha, A, lda, B, ldb),
        "cublasStrsm");
}

void tessera_cublas_dtrsm(const enum CBLAS_ORDER Order,
                          const enum CBLAS_SIDE Side,
                          const enum CBLAS_UPLO Uplo,
                          const enum CBLAS_TRANSPOSE TransA,
                          const enum CBLAS_DIAG Diag, const blasint M,
                          const blasint N, const double alpha, const double *A,
                          const blasint lda, double *B, const blasint ldb) {
  struct sided_args a = sided_args(Order, Side, Uplo, M, N);
  check(cublasDtrsm(handle, a.side, a.uplo, to_cublas_op(TransA),
                    to_cublas_diag(Diag), a.m, a.n, &alpha, A, lda, B, ldb),
        "cublasDtrsm");
}

// ------------------------- level 3 _bytes -----------------------------------
// One helper per argument shape; the public functions only pick the element
// size. `arg` counts from 0, as in the annotations.

static size_t no_size(const char *fn, int arg) {
  fprintf(stderr, "%s: no size for argument %d\n", fn, arg);
  abort();
}

// syrk and syr2k: op(A) and op(B) are N x K, C is N x N. argA, argB and argC
// are the argument numbers (argB is -1 for syrk).
static size_t rank_k_bytes(const char *fn, int arg, int argA, int argB,
                           int argC, enum CBLAS_ORDER order,
                           enum CBLAS_TRANSPOSE trans, blasint n, blasint k,
                           blasint lda, blasint ldb, blasint ldc, size_t elem) {
  if (arg == argA)
    return tessera_matrix_bytes(order, trans, n, k, lda, elem);
  if (arg == argB)
    return tessera_matrix_bytes(order, trans, n, k, ldb, elem);
  if (arg == argC)
    return tessera_matrix_bytes(order, CblasNoTrans, n, n, ldc, elem);
  return no_size(fn, arg);
}

// symm: A is M x M on the left or N x N on the right, B and C are M x N.
static size_t symm_bytes(const char *fn, int arg, enum CBLAS_ORDER order,
                         enum CBLAS_SIDE side, blasint m, blasint n,
                         blasint lda, blasint ldb, blasint ldc, size_t elem) {
  blasint ka = side == CblasLeft ? m : n;
  switch (arg) {
  case 6: // A
    return tessera_matrix_bytes(order, CblasNoTrans, ka, ka, lda, elem);
  case 8: // B
    return tessera_matrix_bytes(order, CblasNoTrans, m, n, ldb, elem);
  case 11: // C
    return tessera_matrix_bytes(order, CblasNoTrans, m, n, ldc, elem);
  }
  return no_size(fn, arg);
}

// trmm and trsm: A is M x M on the left or N x N on the right, B is M x N.
static size_t tri_bytes(const char *fn, int arg, enum CBLAS_ORDER order,
                        enum CBLAS_SIDE side, blasint m, blasint n, blasint lda,
                        blasint ldb, size_t elem) {
  blasint ka = side == CblasLeft ? m : n;
  switch (arg) {
  case 8: // A
    return tessera_matrix_bytes(order, CblasNoTrans, ka, ka, lda, elem);
  case 10: // B
    return tessera_matrix_bytes(order, CblasNoTrans, m, n, ldb, elem);
  }
  return no_size(fn, arg);
}

size_t tessera_cublas_ssyrk_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE Trans,
                                  const blasint N, const blasint K,
                                  const float alpha, const float *A,
                                  const blasint lda, const float beta, float *C,
                                  const blasint ldc) {
  return rank_k_bytes(__func__, arg, 6, -1, 9, Order, Trans, N, K, lda, 0, ldc,
                      sizeof(float));
}

size_t tessera_cublas_dsyrk_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE Trans,
                                  const blasint N, const blasint K,
                                  const double alpha, const double *A,
                                  const blasint lda, const double beta,
                                  double *C, const blasint ldc) {
  return rank_k_bytes(__func__, arg, 6, -1, 9, Order, Trans, N, K, lda, 0, ldc,
                      sizeof(double));
}

size_t tessera_cublas_ssyr2k_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
    const enum CBLAS_TRANSPOSE Trans, const blasint N, const blasint K,
    const float alpha, const float *A, const blasint lda, const float *B,
    const blasint ldb, const float beta, float *C, const blasint ldc) {
  return rank_k_bytes(__func__, arg, 6, 8, 11, Order, Trans, N, K, lda, ldb,
                      ldc, sizeof(float));
}

size_t tessera_cublas_dsyr2k_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_UPLO Uplo,
    const enum CBLAS_TRANSPOSE Trans, const blasint N, const blasint K,
    const double alpha, const double *A, const blasint lda, const double *B,
    const blasint ldb, const double beta, double *C, const blasint ldc) {
  return rank_k_bytes(__func__, arg, 6, 8, 11, Order, Trans, N, K, lda, ldb,
                      ldc, sizeof(double));
}

size_t tessera_cublas_ssymm_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
    const enum CBLAS_UPLO Uplo, const blasint M, const blasint N,
    const float alpha, const float *A, const blasint lda, const float *B,
    const blasint ldb, const float beta, float *C, const blasint ldc) {
  return symm_bytes(__func__, arg, Order, Side, M, N, lda, ldb, ldc,
                    sizeof(float));
}

size_t tessera_cublas_dsymm_bytes(
    int arg, const enum CBLAS_ORDER Order, const enum CBLAS_SIDE Side,
    const enum CBLAS_UPLO Uplo, const blasint M, const blasint N,
    const double alpha, const double *A, const blasint lda, const double *B,
    const blasint ldb, const double beta, double *C, const blasint ldc) {
  return symm_bytes(__func__, arg, Order, Side, M, N, lda, ldb, ldc,
                    sizeof(double));
}

size_t tessera_cublas_strmm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const float alpha,
                                  const float *A, const blasint lda, float *B,
                                  const blasint ldb) {
  return tri_bytes(__func__, arg, Order, Side, M, N, lda, ldb, sizeof(float));
}

size_t tessera_cublas_dtrmm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const double alpha,
                                  const double *A, const blasint lda, double *B,
                                  const blasint ldb) {
  return tri_bytes(__func__, arg, Order, Side, M, N, lda, ldb, sizeof(double));
}

size_t tessera_cublas_strsm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const float alpha,
                                  const float *A, const blasint lda, float *B,
                                  const blasint ldb) {
  return tri_bytes(__func__, arg, Order, Side, M, N, lda, ldb, sizeof(float));
}

size_t tessera_cublas_dtrsm_bytes(int arg, const enum CBLAS_ORDER Order,
                                  const enum CBLAS_SIDE Side,
                                  const enum CBLAS_UPLO Uplo,
                                  const enum CBLAS_TRANSPOSE TransA,
                                  const enum CBLAS_DIAG Diag, const blasint M,
                                  const blasint N, const double alpha,
                                  const double *A, const blasint lda, double *B,
                                  const blasint ldb) {
  return tri_bytes(__func__, arg, Order, Side, M, N, lda, ldb, sizeof(double));
}

// =============================== CUSOLVER ===================================
//
// cuSOLVER takes column-major arrays only, and unlike BLAS a factorization of
// the transpose is not a factorization of the matrix. So:
//
//   potrf, potrs, posv  A is symmetric, and a row-major A is the same matrix
//                       with the other triangle, as for symm.
//   getrf, getrs, gesv  a row-major A is transposed on the device into a
//                       column-major copy (cublas?geam) and back afterwards, as
//                       LAPACKE does on the host.
//   B, in every solve   transposed the same way, except a single right-hand
//                       side with ldb == 1, which already is a column.
//   trtrs               LAPACK's zero-diagonal check, then a cuBLAS trsm, which
//                       takes either layout.
//
// Where they differ from LAPACKE: a layout that is neither row- nor
// column-major gives -1 as in LAPACKE, but any other bad argument aborts, as
// in the cuBLAS wrappers, where LAPACKE returns a negative info. And they skip
// LAPACKE's check of the inputs for NaN, so a NaN in A gives NaNs rather than
// a negative info.

_Static_assert(sizeof(lapack_int) == sizeof(int),
               "cuSOLVER's getrf and getrs take 32-bit pivots");

static cusolverDnHandle_t solver;
static int *dev_info; // where cuSOLVER puts info, on the device

static cusolverDnHandle_t get_solver(void) {
  if (!solver && (cusolverDnCreate(&solver) != CUSOLVER_STATUS_SUCCESS ||
                  cudaMalloc((void **)&dev_info, sizeof(int)) != cudaSuccess)) {
    fprintf(stderr, "tessera: cannot set up cuSOLVER\n");
    abort();
  }
  return solver;
}

static void check_solver(cusolverStatus_t s, const char *name) {
  if (s != CUSOLVER_STATUS_SUCCESS) {
    fprintf(stderr, "tessera: %s failed (%d)\n", name, (int)s);
    abort();
  }
}

static int read_info(void) {
  int info;
  cudaMemcpy(&info, dev_info, sizeof info, cudaMemcpyDeviceToHost);
  return info;
}

static void *dev_alloc(size_t bytes) {
  void *p = NULL;
  if (bytes && cudaMalloc(&p, bytes) != cudaSuccess) {
    fprintf(stderr, "tessera: cudaMalloc of %zu bytes failed\n", bytes);
    abort();
  }
  return p;
}

static size_t elem_size(int dbl) {
  return dbl ? sizeof(double) : sizeof(float);
}

static int bad_layout(int layout) {
  return layout != LAPACK_ROW_MAJOR && layout != LAPACK_COL_MAJOR;
}

static enum CBLAS_UPLO lapack_uplo(char uplo) {
  return toupper((unsigned char)uplo) == 'U' ? CblasUpper : CblasLower;
}

static enum CBLAS_TRANSPOSE lapack_trans(char trans) {
  switch (toupper((unsigned char)trans)) {
  case 'T':
    return CblasTrans;
  case 'C':
    return CblasConjTrans;
  default:
    return CblasNoTrans;
  }
}

// dst = src^T, with src rows x cols and dst cols x rows, both column-major.
static void transpose(int dbl, int rows, int cols, const void *src, int lds,
                      void *dst, int ldd) {
  if (dbl) {
    double one = 1, zero = 0;
    check(cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, &one, src,
                      lds, &zero, dst, ldd, dst, ldd),
          "cublasDgeam");
  } else {
    float one = 1, zero = 0;
    check(cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, &one, src,
                      lds, &zero, dst, ldd, dst, ldd),
          "cublasSgeam");
  }
}

// A column-major view of the rows x cols device matrix x: x itself, or a
// column-major copy of a row-major x.
struct col_view {
  void *data;
  int ld;
  int copied;
};

static struct col_view col_view(int dbl, int layout, void *x, int rows,
                                int cols, int ld) {
  int tight = rows > 1 ? rows : 1;
  if (layout == LAPACK_COL_MAJOR)
    return (struct col_view){x, ld, 0};
  if (cols == 1 && ld == 1) // one row-major column, stored contiguously
    return (struct col_view){x, tight, 0};
  void *copy = dev_alloc((size_t)tight * cols * elem_size(dbl));
  // Read column-major, the row-major x is the cols x rows matrix x^T.
  if (rows > 0 && cols > 0)
    transpose(dbl, cols, rows, x, ld, copy, tight);
  return (struct col_view){copy, tight, 1};
}

// Ends a view: copies it back into x if the call wrote it, and frees the copy.
static void col_done(int dbl, struct col_view v, void *x, int rows, int cols,
                     int ld, int written) {
  if (!v.copied)
    return;
  if (written && rows > 0 && cols > 0)
    transpose(dbl, rows, cols, v.data, v.ld, x, ld);
  cudaFree(v.data);
}

// ------------------- cuSOLVER calls, on column-major data -------------------

static int lu(int dbl, int m, int n, void *a, int lda, int *ipiv) {
  cusolverDnHandle_t h = get_solver();
  int lwork = 0;
  void *work;
  if (dbl) {
    check_solver(cusolverDnDgetrf_bufferSize(h, m, n, a, lda, &lwork),
                 "cusolverDnDgetrf_bufferSize");
    work = dev_alloc((size_t)lwork * sizeof(double));
    check_solver(cusolverDnDgetrf(h, m, n, a, lda, work, ipiv, dev_info),
                 "cusolverDnDgetrf");
  } else {
    check_solver(cusolverDnSgetrf_bufferSize(h, m, n, a, lda, &lwork),
                 "cusolverDnSgetrf_bufferSize");
    work = dev_alloc((size_t)lwork * sizeof(float));
    check_solver(cusolverDnSgetrf(h, m, n, a, lda, work, ipiv, dev_info),
                 "cusolverDnSgetrf");
  }
  cudaFree(work);
  return read_info();
}

static int lu_solve(int dbl, cublasOperation_t trans, int n, int nrhs,
                    const void *a, int lda, const int *ipiv, void *b, int ldb) {
  cusolverDnHandle_t h = get_solver();
  if (dbl)
    check_solver(
        cusolverDnDgetrs(h, trans, n, nrhs, a, lda, ipiv, b, ldb, dev_info),
        "cusolverDnDgetrs");
  else
    check_solver(
        cusolverDnSgetrs(h, trans, n, nrhs, a, lda, ipiv, b, ldb, dev_info),
        "cusolverDnSgetrs");
  return read_info();
}

static int chol(int dbl, cublasFillMode_t uplo, int n, void *a, int lda) {
  cusolverDnHandle_t h = get_solver();
  int lwork = 0;
  void *work;
  if (dbl) {
    check_solver(cusolverDnDpotrf_bufferSize(h, uplo, n, a, lda, &lwork),
                 "cusolverDnDpotrf_bufferSize");
    work = dev_alloc((size_t)lwork * sizeof(double));
    check_solver(cusolverDnDpotrf(h, uplo, n, a, lda, work, lwork, dev_info),
                 "cusolverDnDpotrf");
  } else {
    check_solver(cusolverDnSpotrf_bufferSize(h, uplo, n, a, lda, &lwork),
                 "cusolverDnSpotrf_bufferSize");
    work = dev_alloc((size_t)lwork * sizeof(float));
    check_solver(cusolverDnSpotrf(h, uplo, n, a, lda, work, lwork, dev_info),
                 "cusolverDnSpotrf");
  }
  cudaFree(work);
  return read_info();
}

static int chol_solve(int dbl, cublasFillMode_t uplo, int n, int nrhs,
                      const void *a, int lda, void *b, int ldb) {
  cusolverDnHandle_t h = get_solver();
  if (dbl)
    check_solver(cusolverDnDpotrs(h, uplo, n, nrhs, a, lda, b, ldb, dev_info),
                 "cusolverDnDpotrs");
  else
    check_solver(cusolverDnSpotrs(h, uplo, n, nrhs, a, lda, b, ldb, dev_info),
                 "cusolverDnSpotrs");
  return read_info();
}

// The 1-based index of the first exact zero on the diagonal of the n x n
// device matrix a, or 0. LAPACK's trtrs reports a singular A that way, and
// does not solve.
static int zero_on_diagonal(int dbl, int n, const void *a, int lda) {
  int i = 0; // the first diagonal element of least magnitude
  size_t at;
  if (dbl) {
    check(cublasIdamin(handle, n, a, lda + 1, &i), "cublasIdamin");
    double v = 1;
    at = (size_t)(i - 1) * (lda + 1);
    if (i > 0)
      cudaMemcpy(&v, (const double *)a + at, sizeof v, cudaMemcpyDeviceToHost);
    return v == 0 ? i : 0;
  }
  check(cublasIsamin(handle, n, a, lda + 1, &i), "cublasIsamin");
  float v = 1;
  at = (size_t)(i - 1) * (lda + 1);
  if (i > 0)
    cudaMemcpy(&v, (const float *)a + at, sizeof v, cudaMemcpyDeviceToHost);
  return v == 0 ? i : 0;
}

// --------------- the LAPACKE routines, for either precision ----------------

static lapack_int gpu_getrf(int dbl, int layout, int m, int n, void *a, int lda,
                            lapack_int *ipiv) {
  if (bad_layout(layout))
    return -1;
  if (m == 0 || n == 0)
    return 0;
  struct col_view A = col_view(dbl, layout, a, m, n, lda);
  int info = lu(dbl, m, n, A.data, A.ld, ipiv);
  col_done(dbl, A, a, m, n, lda, 1);
  return info;
}

static lapack_int gpu_getrs(int dbl, int layout, char trans, int n, int nrhs,
                            const void *a, int lda, const lapack_int *ipiv,
                            void *b, int ldb) {
  if (bad_layout(layout))
    return -1;
  if (n == 0 || nrhs == 0)
    return 0;
  struct col_view A = col_view(dbl, layout, (void *)a, n, n, lda);
  struct col_view B = col_view(dbl, layout, b, n, nrhs, ldb);
  int info = lu_solve(dbl, to_cublas_real_op(lapack_trans(trans), 0), n, nrhs,
                      A.data, A.ld, ipiv, B.data, B.ld);
  col_done(dbl, A, (void *)a, n, n, lda, 0);
  col_done(dbl, B, b, n, nrhs, ldb, 1);
  return info;
}

// As LAPACK's gesv: no solve if the factorization finds A singular.
static lapack_int gpu_gesv(int dbl, int layout, int n, int nrhs, void *a,
                           int lda, lapack_int *ipiv, void *b, int ldb) {
  if (bad_layout(layout))
    return -1;
  if (n == 0)
    return 0;
  struct col_view A = col_view(dbl, layout, a, n, n, lda);
  int info = lu(dbl, n, n, A.data, A.ld, ipiv);
  if (info == 0 && nrhs > 0) {
    struct col_view B = col_view(dbl, layout, b, n, nrhs, ldb);
    info =
        lu_solve(dbl, CUBLAS_OP_N, n, nrhs, A.data, A.ld, ipiv, B.data, B.ld);
    col_done(dbl, B, b, n, nrhs, ldb, 1);
  }
  col_done(dbl, A, a, n, n, lda, 1);
  return info;
}

static lapack_int gpu_potrf(int dbl, int layout, char uplo, int n, void *a,
                            int lda) {
  if (bad_layout(layout))
    return -1;
  if (n == 0)
    return 0;
  return chol(dbl,
              to_cublas_fill(lapack_uplo(uplo), layout == LAPACK_ROW_MAJOR), n,
              a, lda);
}

static lapack_int gpu_potrs(int dbl, int layout, char uplo, int n, int nrhs,
                            const void *a, int lda, void *b, int ldb) {
  if (bad_layout(layout))
    return -1;
  if (n == 0 || nrhs == 0)
    return 0;
  struct col_view B = col_view(dbl, layout, b, n, nrhs, ldb);
  int info = chol_solve(
      dbl, to_cublas_fill(lapack_uplo(uplo), layout == LAPACK_ROW_MAJOR), n,
      nrhs, a, lda, B.data, B.ld);
  col_done(dbl, B, b, n, nrhs, ldb, 1);
  return info;
}

// As LAPACK's posv: no solve if A is not positive definite.
static lapack_int gpu_posv(int dbl, int layout, char uplo, int n, int nrhs,
                           void *a, int lda, void *b, int ldb) {
  if (bad_layout(layout))
    return -1;
  if (n == 0)
    return 0;
  cublasFillMode_t fill =
      to_cublas_fill(lapack_uplo(uplo), layout == LAPACK_ROW_MAJOR);
  int info = chol(dbl, fill, n, a, lda);
  if (info == 0 && nrhs > 0) {
    struct col_view B = col_view(dbl, layout, b, n, nrhs, ldb);
    info = chol_solve(dbl, fill, n, nrhs, a, lda, B.data, B.ld);
    col_done(dbl, B, b, n, nrhs, ldb, 1);
  }
  return info;
}

static lapack_int gpu_trtrs(int dbl, int layout, char uplo, char trans,
                            char diag, int n, int nrhs, const void *a, int lda,
                            void *b, int ldb) {
  if (bad_layout(layout))
    return -1;
  if (n == 0)
    return 0;
  int unit = toupper((unsigned char)diag) == 'U';
  if (!unit) {
    int zero = zero_on_diagonal(dbl, n, a, lda);
    if (zero)
      return zero;
  }
  if (nrhs == 0)
    return 0;
  // B = op(A)^-1 B, a left-sided trsm.
  struct sided_args s = sided_args((enum CBLAS_ORDER)layout, CblasLeft,
                                   lapack_uplo(uplo), n, nrhs);
  cublasOperation_t op = to_cublas_real_op(lapack_trans(trans), 0);
  cublasDiagType_t dg = unit ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
  if (dbl) {
    double one = 1;
    check(cublasDtrsm(handle, s.side, s.uplo, op, dg, s.m, s.n, &one, a, lda, b,
                      ldb),
          "cublasDtrsm");
  } else {
    float one = 1;
    check(cublasStrsm(handle, s.side, s.uplo, op, dg, s.m, s.n, &one, a, lda, b,
                      ldb),
          "cublasStrsm");
  }
  return 0;
}

// --------------------------- LAPACK _bytes ----------------------------------

static size_t lapack_matrix_bytes(int layout, int rows, int cols, int ld,
                                  size_t elem) {
  return tessera_matrix_bytes((enum CBLAS_ORDER)layout, CblasNoTrans, rows,
                              cols, ld, elem);
}

static size_t pivot_bytes(int count) {
  return count > 0 ? (size_t)count * sizeof(lapack_int) : 0;
}

// The argument numbers count from 0, as in the annotations.
static size_t getrf_bytes(const char *fn, int arg, int layout, int m, int n,
                          int lda, size_t elem) {
  switch (arg) {
  case 3: // a, m x n
    return lapack_matrix_bytes(layout, m, n, lda, elem);
  case 5: // ipiv, min(m, n)
    return pivot_bytes(m < n ? m : n);
  }
  return no_size(fn, arg);
}

// getrs and gesv: a is n x n, ipiv n, b n x nrhs.
static size_t lu_solve_bytes(const char *fn, int arg, int argA, int argIpiv,
                             int argB, int layout, int n, int nrhs, int lda,
                             int ldb, size_t elem) {
  if (arg == argA)
    return lapack_matrix_bytes(layout, n, n, lda, elem);
  if (arg == argIpiv)
    return pivot_bytes(n);
  if (arg == argB)
    return lapack_matrix_bytes(layout, n, nrhs, ldb, elem);
  return no_size(fn, arg);
}

// potrf, potrs, posv and trtrs: a is n x n, b n x nrhs (argB is -1 for potrf).
static size_t square_solve_bytes(const char *fn, int arg, int argA, int argB,
                                 int layout, int n, int nrhs, int lda, int ldb,
                                 size_t elem) {
  if (arg == argA)
    return lapack_matrix_bytes(layout, n, n, lda, elem);
  if (arg == argB)
    return lapack_matrix_bytes(layout, n, nrhs, ldb, elem);
  return no_size(fn, arg);
}

lapack_int tessera_cusolver_sgetrf(int matrix_layout, lapack_int m,
                                   lapack_int n, float *a, lapack_int lda,
                                   lapack_int *ipiv) {
  return gpu_getrf(0, matrix_layout, m, n, a, lda, ipiv);
}

lapack_int tessera_cusolver_dgetrf(int matrix_layout, lapack_int m,
                                   lapack_int n, double *a, lapack_int lda,
                                   lapack_int *ipiv) {
  return gpu_getrf(1, matrix_layout, m, n, a, lda, ipiv);
}

lapack_int tessera_cusolver_sgetrs(int matrix_layout, char trans, lapack_int n,
                                   lapack_int nrhs, const float *a,
                                   lapack_int lda, const lapack_int *ipiv,
                                   float *b, lapack_int ldb) {
  return gpu_getrs(0, matrix_layout, trans, n, nrhs, a, lda, ipiv, b, ldb);
}

lapack_int tessera_cusolver_dgetrs(int matrix_layout, char trans, lapack_int n,
                                   lapack_int nrhs, const double *a,
                                   lapack_int lda, const lapack_int *ipiv,
                                   double *b, lapack_int ldb) {
  return gpu_getrs(1, matrix_layout, trans, n, nrhs, a, lda, ipiv, b, ldb);
}

lapack_int tessera_cusolver_sgesv(int matrix_layout, lapack_int n,
                                  lapack_int nrhs, float *a, lapack_int lda,
                                  lapack_int *ipiv, float *b, lapack_int ldb) {
  return gpu_gesv(0, matrix_layout, n, nrhs, a, lda, ipiv, b, ldb);
}

lapack_int tessera_cusolver_dgesv(int matrix_layout, lapack_int n,
                                  lapack_int nrhs, double *a, lapack_int lda,
                                  lapack_int *ipiv, double *b, lapack_int ldb) {
  return gpu_gesv(1, matrix_layout, n, nrhs, a, lda, ipiv, b, ldb);
}

lapack_int tessera_cusolver_spotrf(int matrix_layout, char uplo, lapack_int n,
                                   float *a, lapack_int lda) {
  return gpu_potrf(0, matrix_layout, uplo, n, a, lda);
}

lapack_int tessera_cusolver_dpotrf(int matrix_layout, char uplo, lapack_int n,
                                   double *a, lapack_int lda) {
  return gpu_potrf(1, matrix_layout, uplo, n, a, lda);
}

lapack_int tessera_cusolver_spotrs(int matrix_layout, char uplo, lapack_int n,
                                   lapack_int nrhs, const float *a,
                                   lapack_int lda, float *b, lapack_int ldb) {
  return gpu_potrs(0, matrix_layout, uplo, n, nrhs, a, lda, b, ldb);
}

lapack_int tessera_cusolver_dpotrs(int matrix_layout, char uplo, lapack_int n,
                                   lapack_int nrhs, const double *a,
                                   lapack_int lda, double *b, lapack_int ldb) {
  return gpu_potrs(1, matrix_layout, uplo, n, nrhs, a, lda, b, ldb);
}

lapack_int tessera_cusolver_sposv(int matrix_layout, char uplo, lapack_int n,
                                  lapack_int nrhs, float *a, lapack_int lda,
                                  float *b, lapack_int ldb) {
  return gpu_posv(0, matrix_layout, uplo, n, nrhs, a, lda, b, ldb);
}

lapack_int tessera_cusolver_dposv(int matrix_layout, char uplo, lapack_int n,
                                  lapack_int nrhs, double *a, lapack_int lda,
                                  double *b, lapack_int ldb) {
  return gpu_posv(1, matrix_layout, uplo, n, nrhs, a, lda, b, ldb);
}

lapack_int tessera_cusolver_strtrs(int matrix_layout, char uplo, char trans,
                                   char diag, lapack_int n, lapack_int nrhs,
                                   const float *a, lapack_int lda, float *b,
                                   lapack_int ldb) {
  return gpu_trtrs(0, matrix_layout, uplo, trans, diag, n, nrhs, a, lda, b,
                   ldb);
}

lapack_int tessera_cusolver_dtrtrs(int matrix_layout, char uplo, char trans,
                                   char diag, lapack_int n, lapack_int nrhs,
                                   const double *a, lapack_int lda, double *b,
                                   lapack_int ldb) {
  return gpu_trtrs(1, matrix_layout, uplo, trans, diag, n, nrhs, a, lda, b,
                   ldb);
}

size_t tessera_cusolver_sgetrf_bytes(int arg, int matrix_layout, lapack_int m,
                                     lapack_int n, float *a, lapack_int lda,
                                     lapack_int *ipiv) {
  return getrf_bytes(__func__, arg, matrix_layout, m, n, lda, sizeof(float));
}

size_t tessera_cusolver_dgetrf_bytes(int arg, int matrix_layout, lapack_int m,
                                     lapack_int n, double *a, lapack_int lda,
                                     lapack_int *ipiv) {
  return getrf_bytes(__func__, arg, matrix_layout, m, n, lda, sizeof(double));
}

size_t tessera_cusolver_sgetrs_bytes(int arg, int matrix_layout, char trans,
                                     lapack_int n, lapack_int nrhs,
                                     const float *a, lapack_int lda,
                                     const lapack_int *ipiv, float *b,
                                     lapack_int ldb) {
  return lu_solve_bytes(__func__, arg, 4, 6, 7, matrix_layout, n, nrhs, lda,
                        ldb, sizeof(float));
}

size_t tessera_cusolver_dgetrs_bytes(int arg, int matrix_layout, char trans,
                                     lapack_int n, lapack_int nrhs,
                                     const double *a, lapack_int lda,
                                     const lapack_int *ipiv, double *b,
                                     lapack_int ldb) {
  return lu_solve_bytes(__func__, arg, 4, 6, 7, matrix_layout, n, nrhs, lda,
                        ldb, sizeof(double));
}

size_t tessera_cusolver_sgesv_bytes(int arg, int matrix_layout, lapack_int n,
                                    lapack_int nrhs, float *a, lapack_int lda,
                                    lapack_int *ipiv, float *b,
                                    lapack_int ldb) {
  return lu_solve_bytes(__func__, arg, 3, 5, 6, matrix_layout, n, nrhs, lda,
                        ldb, sizeof(float));
}

size_t tessera_cusolver_dgesv_bytes(int arg, int matrix_layout, lapack_int n,
                                    lapack_int nrhs, double *a, lapack_int lda,
                                    lapack_int *ipiv, double *b,
                                    lapack_int ldb) {
  return lu_solve_bytes(__func__, arg, 3, 5, 6, matrix_layout, n, nrhs, lda,
                        ldb, sizeof(double));
}

size_t tessera_cusolver_spotrf_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, float *a, lapack_int lda) {
  return square_solve_bytes(__func__, arg, 3, -1, matrix_layout, n, 0, lda, 0,
                            sizeof(float));
}

size_t tessera_cusolver_dpotrf_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, double *a, lapack_int lda) {
  return square_solve_bytes(__func__, arg, 3, -1, matrix_layout, n, 0, lda, 0,
                            sizeof(double));
}

size_t tessera_cusolver_spotrs_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, lapack_int nrhs,
                                     const float *a, lapack_int lda, float *b,
                                     lapack_int ldb) {
  return square_solve_bytes(__func__, arg, 4, 6, matrix_layout, n, nrhs, lda,
                            ldb, sizeof(float));
}

size_t tessera_cusolver_dpotrs_bytes(int arg, int matrix_layout, char uplo,
                                     lapack_int n, lapack_int nrhs,
                                     const double *a, lapack_int lda, double *b,
                                     lapack_int ldb) {
  return square_solve_bytes(__func__, arg, 4, 6, matrix_layout, n, nrhs, lda,
                            ldb, sizeof(double));
}

size_t tessera_cusolver_sposv_bytes(int arg, int matrix_layout, char uplo,
                                    lapack_int n, lapack_int nrhs, float *a,
                                    lapack_int lda, float *b, lapack_int ldb) {
  return square_solve_bytes(__func__, arg, 4, 6, matrix_layout, n, nrhs, lda,
                            ldb, sizeof(float));
}

size_t tessera_cusolver_dposv_bytes(int arg, int matrix_layout, char uplo,
                                    lapack_int n, lapack_int nrhs, double *a,
                                    lapack_int lda, double *b, lapack_int ldb) {
  return square_solve_bytes(__func__, arg, 4, 6, matrix_layout, n, nrhs, lda,
                            ldb, sizeof(double));
}

size_t tessera_cusolver_strtrs_bytes(int arg, int matrix_layout, char uplo,
                                     char trans, char diag, lapack_int n,
                                     lapack_int nrhs, const float *a,
                                     lapack_int lda, float *b, lapack_int ldb) {
  return square_solve_bytes(__func__, arg, 6, 8, matrix_layout, n, nrhs, lda,
                            ldb, sizeof(float));
}

size_t tessera_cusolver_dtrtrs_bytes(int arg, int matrix_layout, char uplo,
                                     char trans, char diag, lapack_int n,
                                     lapack_int nrhs, const double *a,
                                     lapack_int lda, double *b,
                                     lapack_int ldb) {
  return square_solve_bytes(__func__, arg, 6, 8, matrix_layout, n, nrhs, lda,
                            ldb, sizeof(double));
}
