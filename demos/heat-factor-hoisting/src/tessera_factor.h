// Decomposes LAPACKE_dgesv into a factorization and a solve, so that
// tessera-hoist-invariant can move the factorization out of a loop that solves
// with an unchanged matrix. Tessera itself knows nothing about factorizations:
// the rule below splits the call, tl.factor is a pure op (it reads its matrix
// and returns new memory), and the hoisting pass decides by itself whether the
// matrix is unchanged in the loop.
//
// tl.factor tries Cholesky on a symmetric matrix and falls back to LU, so the
// solve is right for any non-singular matrix. Like the paper's rules, the
// rewrite leaves the caller's matrix and ipiv as they were, rather than
// overwritten with LU factors: they are scratch to the program.
//
// Injected into every reactant-clang arm with -include; the annotations and
// the rule are only on with -DTESSERA_FACTOR (off: the rcbase control).
#ifndef TESSERA_FACTOR_H
#define TESSERA_FACTOR_H

#include "lapacke_names.h"
#include <stdlib.h>
#include <string.h>

#ifdef TESSERA_FACTOR

__attribute__((tessera_op(
    "lapack.gesv(layout, n, nrhs, a, lda, ipiv, b, ldb)")))
lapack_int LAPACKE(dgesv)(int layout, lapack_int n, lapack_int nrhs,
                               double *a, lapack_int lda, lapack_int *ipiv,
                               double *b, lapack_int ldb);

// The C library's free, so a rule can release what tl.factor returns.
__attribute__((tessera_op("c.free(p)"))) void free(void *p);

// A factorization in one malloc'd block, so free() releases all of it.
struct tl_factorization {
  lapack_int n;
  int cholesky;
  lapack_int *ipiv;
  double lu[];
};

// Factor the n x n row-major matrix at a (leading dimension lda) into new
// memory: Cholesky if a is exactly symmetric and positive definite, else LU.
// a is only read. Returns null if a is singular.
__attribute__((pure_tessera_op("tl.factor(layout, n, a, lda)"), noinline))
static struct tl_factorization *tl_factor(int layout, lapack_int n,
                                          const double *a, lapack_int lda) {
  size_t cells = (size_t)n * n;
  struct tl_factorization *f = (struct tl_factorization *)malloc(
      sizeof(*f) + sizeof(double) * cells + sizeof(lapack_int) * n);
  if (!f)
    return NULL;
  f->n = n;
  f->ipiv = (lapack_int *)(f->lu + cells);
  int symmetric = 1;
  for (lapack_int i = 0; i < n; ++i)
    for (lapack_int j = 0; j < n; ++j) {
      f->lu[i * n + j] = a[i * lda + j];
      if (j < i && a[i * lda + j] != a[j * lda + i])
        symmetric = 0;
    }
  f->cholesky = symmetric && LAPACKE(dpotrf)(LAPACK_ROW_MAJOR, 'L', n,
                                                  f->lu, n) == 0;
  if (!f->cholesky) {
    for (lapack_int i = 0; i < n; ++i)
      memcpy(f->lu + (size_t)i * n, a + (size_t)i * lda, sizeof(double) * n);
    if (LAPACKE(dgetrf)(LAPACK_ROW_MAJOR, n, n, f->lu, n, f->ipiv) != 0) {
      free(f);
      return NULL;
    }
  }
  return f;
}

// Solve with a factorization: b := A^-1 b for nrhs right-hand sides.
__attribute__((tessera_op("tl.solve_factored(f, nrhs, b, ldb)"),
               tessera_readonly("f"), noinline))
static lapack_int tl_solve_factored(struct tl_factorization *f,
                                    lapack_int nrhs, double *b,
                                    lapack_int ldb) {
  if (!f)
    return 1;
  return f->cholesky
             ? LAPACKE(dpotrs)(LAPACK_ROW_MAJOR, 'L', f->n, nrhs, f->lu,
                                    f->n, b, ldb)
             : LAPACKE(dgetrs)(LAPACK_ROW_MAJOR, 'N', f->n, nrhs, f->lu,
                                    f->n, f->ipiv, b, ldb);
}

#pragma optimize "lapack.gesv(layout, n, nrhs, a, lda, ipiv, b, ldb) -> f = tl.factor(layout, n, a, lda); r = tl.solve_factored(f, nrhs, b, ldb); c.free(f); r"

#endif /* TESSERA_FACTOR */
#endif
