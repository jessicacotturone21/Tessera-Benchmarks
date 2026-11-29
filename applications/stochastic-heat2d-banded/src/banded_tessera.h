/* Annotations for stochastic_heat2d's dense solver, injected with
   -include banded_tessera.h and active only under -DBANDED_TESSERA.

   r8mat_fs(n, a, x) solves the dense n x n column-major system a * x = rhs by
   Gaussian elimination with partial pivoting; x holds the right-hand side on
   entry and the solution on return, and a is only read (r8mat_fs works on a
   copy). The program passes it a five-point finite-difference matrix, which
   is banded, but nothing in the program states that, and the matrix is
   assembled into malloc'd memory whose off-band entries the program never
   writes. So the helper checks the band at run time, every call: it finds the
   lower and upper bandwidths kl and ku by reading the whole matrix (O(n^2),
   against O(n^2 kl) for r8mat_fs on a banded matrix and O(n^3) on a full
   one), and calls LAPACK's banded solver dgbsv when kl + ku < n / 4. If the
   matrix is not narrow enough, or dgbsv finds it singular, it calls the
   original r8mat_fs, through a volatile pointer so that the rule does not
   rewrite that call as well.

   Two forms of the rule:
   - default: r8mat_fs -> tl.r8mat_fs_banded, which checks and solves;
   - -DBANDED_SPLIT: r8mat_fs -> w = tl.bandwidth(n, a); tl.solve_in_band(...).
     tl.bandwidth is a pure op (it only reads a and returns a number), so
     tessera-hoist-invariant can move it out of a loop that solves repeatedly
     with a matrix the loop does not change, and the check is paid once. */
#ifndef BANDED_TESSERA_H
#define BANDED_TESSERA_H
#ifdef BANDED_TESSERA
#include "blas_names.h"
#include <stdlib.h>
#include <string.h>

__attribute__((tessera_op("lin.dense_solve(n, a, x)"),
               tessera_unchanged("a"))) void
r8mat_fs(int n, __attribute__((noescape)) double a[],
         __attribute__((noescape)) double x[]);

/* interior() fills the matrix and right-hand side it is given and keeps no
   pointer to them (true of the program's code), so a matrix it filled is still
   reached only through the caller's pointer: needed for tl.bandwidth to move
   out of a loop that writes other memory. */
void interior(__attribute__((noescape)) double omega[], int nx, int ny,
              __attribute__((noescape)) double x[],
              __attribute__((noescape)) double y[],
              double f(double x, double y), int n,
              __attribute__((noescape)) double a[],
              __attribute__((noescape)) double rhs[]);

extern void BLAS_FN(dgbsv)(const int *n, const int *kl, const int *ku,
                           const int *nrhs, double *ab, const int *ldab,
                           int *ipiv, double *b, const int *ldb, int *info);

/* The original solver; the volatile load keeps the rewrite away from this call.
 */
static void (*volatile tl_r8mat_fs_original)(int, double[],
                                             double[]) = r8mat_fs;

/* The lower and upper bandwidths of the n x n column-major matrix a, as
   kl * 2^32 + ku, or -1 if some column is all zero (singular: let the original
   report it). Reads every entry once, without branches, so that the compiler
   vectorizes the loop: a scan that stops at the first non-zero entry from
   either end reads fewer entries but was twice as slow. */
__attribute__((pure_tessera_op("tl.bandwidth(n, a)"),
               noinline)) static long long
tl_bandwidth(int n, __attribute__((noescape)) const double *a) {
  long long kl = 0, ku = 0;
  for (int j = 0; j < n; ++j) {
    const double *col = a + (size_t)j * n;
    int first = n, last = -1;
    for (int i = 0; i < n; ++i) {
      int nz = col[i] != 0.0, lo = nz ? i : n, hi = nz ? i : -1;
      first = lo < first ? lo : first;
      last = hi > last ? hi : last;
    }
    if (last < 0)
      return -1;
    if (j - first > ku)
      ku = j - first;
    if (last - j > kl)
      kl = last - j;
  }
  return (kl << 32) | ku;
}

/* Solves a * x = rhs with dgbsv, given a's bandwidths w from tl_bandwidth, if
   the band is narrow; otherwise, or if dgbsv fails, with the original. */
__attribute__((tessera_op("tl.solve_in_band(n, w, a, x)"),
               tessera_unchanged("a"), noinline)) static void
tl_solve_in_band(int n, long long w, __attribute__((noescape)) double a[],
                 __attribute__((noescape)) double x[]) {
  if (w >= 0) {
    int kl = (int)(w >> 32), ku = (int)(w & 0xffffffff);
    if (kl + ku < n / 4) {
      int ldab = 2 * kl + ku + 1, nrhs = 1, info = 0;
      double *ab = (double *)malloc(sizeof(double) * ((size_t)ldab * n + n));
      int *ipiv = (int *)malloc(sizeof(int) * n);
      double *b = ab + (size_t)ldab * n;
      for (int j = 0; j < n; ++j) {
        double *abj = ab + (size_t)j * ldab;
        int lo = j - ku > 0 ? j - ku : 0, hi = j + kl < n - 1 ? j + kl : n - 1;
        memset(abj, 0, sizeof(double) * ldab);
        for (int i = lo; i <= hi; ++i)
          abj[kl + ku + i - j] = a[i + (size_t)j * n];
      }
      memcpy(b, x, sizeof(double) * n);
      BLAS_FN(dgbsv)(&n, &kl, &ku, &nrhs, ab, &ldab, ipiv, b, &n, &info);
      if (info == 0)
        memcpy(x, b, sizeof(double) * n);
      free(ipiv);
      free(ab);
      if (info == 0)
        return;
    }
  }
  tl_r8mat_fs_original(n, a, x);
}

#ifdef BANDED_SPLIT
#pragma optimize                                                               \
    "lin.dense_solve(n, a, x) -> w = tl.bandwidth(n, a); tl.solve_in_band(n, w, a, x)"
#else
__attribute__((tessera_op("tl.r8mat_fs_banded(n, a, x)"),
               tessera_unchanged("a"), noinline)) static void
tl_r8mat_fs_banded(int n, __attribute__((noescape)) double a[],
                   __attribute__((noescape)) double x[]) {
  tl_solve_in_band(n, tl_bandwidth(n, a), a, x);
}
#pragma optimize "lin.dense_solve(n, a, x) -> tl.r8mat_fs_banded(n, a, x)"
#endif
#endif
#endif
