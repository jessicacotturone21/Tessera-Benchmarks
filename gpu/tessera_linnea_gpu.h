// Linnea's kernel-selection rules
// (kernels/openblas-linnea/src/tessera_openblas.h) on top of tessera_gpu.h, for
// bench_linnea.c.
//
// The rules are Linnea's L1-L6, word for word, with the op names changed to
// tessera_gpu.h's (lapack.gesv is lapack.dgesv there, blas.gemm blas.dgemm,
// and so on): the two headers annotate the same OpenBLAS functions, so only
// one of them can be included. A Linnea rule rewrites a general call into the
// specialized one a stated fact allows; tessera_gpu.h's rules then move that
// call to cuBLAS or cuSOLVER when a GPU is available. dlacpy and the tl_
// helpers have no GPU version and stay on the CPU.
//
// -DTESSERA_NO_LINNEA_RULES drops L1-L6 and leaves tessera_gpu.h's rules
// alone.
//
// Contract assumed by the gesv rules: the caller uses only the solution in
// `b`; the factorization left in `a` and the pivots in `ipiv` are scratch.
#ifndef TESSERA_LINNEA_GPU_H
#define TESSERA_LINNEA_GPU_H

#include "tessera_gpu.h"

// CBLAS enumerators, as integers usable in rules.
//   101 RowMajor  111 NoTrans  112 Trans  121 Upper  122 Lower
//   131 NonUnit   141 Left     142 Right
// LAPACK characters: 'L' = 76, 'U' = 85, 'N' = 78, 'A' = 65.

// L4's copy; tessera_gpu.h does not declare it.
__attribute__((tessera_op("lapack.dlacpy(layout, uplo, m, n, a, lda, b, ldb)"),
               tessera_unchanged("a"))) lapack_int
scipy_LAPACKE_dlacpy(int layout, char uplo, lapack_int m, lapack_int n,
                     const double *a, lapack_int lda, double *b,
                     lapack_int ldb);

// --- Three O(n^2) helpers OpenBLAS lacks, as in Linnea's header -----------
// tl_symmetrize: mirror the lower triangle of a row-major n x n matrix into
// its upper triangle (BLAS syrk writes one triangle only).
// tl_dgmm: C = diag(x) * A (side = 141) or A * diag(x) (side = 142), with the
// diagonal read at stride incx; the interface follows cuBLAS cublasDgmm.
// tl_diagsv: B := diag(d)^-1 B for row-major B (n x nrhs), d at stride incd.
// Returns 0 like LAPACKE, or i + 1 if d[i] is zero.
__attribute__((tessera_op("tl.symmetrize(n, c, ldc)"), noinline)) static void
tl_symmetrize(int n, double *c, int ldc) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < i; ++j)
      c[j * ldc + i] = c[i * ldc + j];
}

__attribute__((
    tessera_op("tl.dgmm(side, m, n, alpha, a, lda, x, incx, c, ldc)"),
    noinline)) static void
tl_dgmm(int side, int m, int n, double alpha, const double *a, int lda,
        const double *x, int incx, double *c, int ldc) {
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      c[i * ldc + j] = alpha * a[i * lda + j] * x[(side == 141 ? i : j) * incx];
}

__attribute__((tessera_op("tl.diagsv(n, nrhs, d, incd, b, ldb)"),
               noinline)) static int
tl_diagsv(int n, int nrhs, const double *d, int incd, double *b, int ldb) {
  for (int i = 0; i < n; ++i) {
    double di = d[i * incd];
    if (di == 0.0)
      return i + 1;
    for (int j = 0; j < nrhs; ++j)
      b[i * ldb + j] /= di;
  }
  return 0;
}

#ifndef TESSERA_NO_LINNEA_RULES
// L1. SPD system: LU (gesv) -> Cholesky (posv).            Linnea: POSV/POTRF
#pragma optimize                                                               \
    "if SPD(a), lapack.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> lapack.dposv(layout, 76, n, nrhs, a, lda, b, ldb)"

// L2. Triangular system: LU -> triangular solve.            Linnea: TRSM
#pragma optimize                                                               \
    "if triangular_lower(a), lapack.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> lapack.dtrtrs(layout, 76, 78, 78, n, nrhs, a, lda, b, ldb)"
#pragma optimize                                                               \
    "if triangular_upper(a), lapack.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> lapack.dtrtrs(layout, 85, 78, 78, n, nrhs, a, lda, b, ldb)"

// L3. Gram product A^T A: GEMM -> SYRK + mirror.            Linnea: SYRK
#pragma optimize                                                               \
    "if layout == 101 && ta == 112 && tb == 111 && lda == ldb && beta == 0.0, blas.dgemm(layout, ta, tb, m, n, k, alpha, a, lda, a, ldb, beta, c, ldc) -> blas.dsyrk(layout, 122, 112, n, k, alpha, a, lda, beta, c, ldc); tl.symmetrize(n, c, ldc)"

// L4. Triangular factor in a product: GEMM -> copy + TRMM.  Linnea: TRMM
#pragma optimize                                                               \
    "if triangular_upper(a) && ta == 111 && tb == 111 && m == k && beta == 0.0, blas.dgemm(layout, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) -> lapack.dlacpy(layout, 65, m, n, b, ldb, c, ldc); blas.dtrmm(layout, 141, 121, 111, 131, m, n, alpha, a, lda, c, ldc)"

// L5. Diagonal factor in a product: GEMM -> scaling.        Linnea: DIAGSCAL
#pragma optimize                                                               \
    "if diagonal(b) && layout == 101 && ta == 111 && tb == 111 && k == n && beta == 0.0, blas.dgemm(layout, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) -> tl.dgmm(142, m, n, alpha, a, lda, b, ldb + 1, c, ldc)"

// L6. Diagonal system: LU -> diagonal solve.                Linnea: DIAGSV
#pragma optimize                                                               \
    "if diagonal(a) && layout == 101, lapack.dgesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> tl.diagsv(n, nrhs, a, lda + 1, b, ldb)"
#endif // TESSERA_NO_LINNEA_RULES

#endif
