// Minimal benchmark for the optimization:
//   blas.gemv(y, lapack.getri(lapack.getrf(a)), x)  ->  lapack.gesv(a, x)
//
// i.e. inv(A) @ b -> solve(A, b), the "don't invert that matrix" anti-pattern.
//
// This is the stripped-down companion to lapack_inv_solve_bench.c. That file
// sweeps conditioning, measures backward error, and builds test matrices with a
// Householder construction of exact condition number. All of that is dropped
// here. What is left is one question: how much time does replacing inv-then-
// multiply with a solve actually save?
//
// TWO DIFFERENCES FROM lapack_inv_solve_bench.c THAT ARE NOT SIMPLIFICATIONS
//
// 1. The LAPACK and CBLAS entry points are called directly, from this file,
//    rather than through the tsr_inv / tsr_matvec wrappers in
//    tessera_lapack.c. That is not a style preference. The rule matches
//    gemv(getri(getrf(...))), and in the wrapper arrangement that chain exists
//    only inside tessera_lapack.c -- a translation unit deliberately compiled
//    WITHOUT -DTESSERA_ENABLE_ANNOTATIONS. The benchmark TU calls only the
//    noinline wrappers, so it contains no annotated call sites and the rule has
//    nothing to match. Calling the entry points directly puts the matched chain
//    in the annotated TU, which is also what the header intends: "a program
//    that already calls LAPACKE_dgetrf / LAPACKE_dgetri / cblas_dgemv gets the
//    rewrite by including this header and recompiling."
//
// 2. Both paths are timed in the same binary. The MPFR benchmarks cannot do
//    this -- there the rewrite's target replaces the call outright -- but here
//    inv-then-multiply and solve are both things you can just write, so the
//    headroom is measurable today, with gcc, without Reactant working at all.
//    That makes this file useful as a gate: if the ratio below is not worth
//    having, no annotation work is justified.
//
// HOW TO READ THE RATIO IN EACH ARM
//
//   baseline / gxx : path A really is inv-then-multiply, so the ratio is the
//                    headroom the rewrite is chasing. Expect it to approach 3x
//                    as n grows -- forming an explicit inverse costs ~2n^3
//                    (getrf ~2/3 n^3 then getri ~4/3 n^3) against ~2/3 n^3 for
//                    a direct solve.
//
//                    Measured, gcc 13.3.0 -O2 -march=native, OpenBLAS single
//                    threaded, ms per op, median of three runs:
//
//                      n     inv+gemv    gesv    speedup
//                      64      0.0407  0.0184      2.52x
//                     128      0.2434  0.0960      2.59x
//                     256      1.5521  0.5932      2.59x
//                     512      9.6939  3.3339      2.79x
//
//                    The trend is the predicted one -- rising with n toward
//                    the 3x flop asymptote and short of it at every size,
//                    because the O(n^2) memcpy and the call overhead that both
//                    paths pay do not shrink as fast as the O(n^3) kernel they
//                    sit next to.
//   annotated      : if the rewrite fired, path A *is* a gesv call, so the
//                    ratio should collapse to ~1.0. That collapse is the
//                    clearest single-number check that the rule matched --
//                    easier to read than grepping the IR.
//
// Build (baseline). Written on one line: a trailing backslash inside a //
// comment is a line continuation and swallows the next line.
//
//   gcc -O2 -march=native lapack_inv_solve_simple.c -L$OPENBLAS/lib -lopenblas
//       -Wl,-rpath,$OPENBLAS/lib -lm -o lapack_inv_solve_simple_gxx
//
// Run with OPENBLAS_NUM_THREADS=1. Threaded OpenBLAS adds scheduling noise at
// these sizes and, worse, parallelizes getri and gesv to different degrees, so
// the ratio would stop being the flop-count ratio the rewrite is about.
//
// Build (annotated): same, with reactant-clang, the plugin flags, and
// -DTESSERA_ENABLE_ANNOTATIONS.
//
// The real OpenBLAS headers are included normally. The tessera_op attributes
// live on the actual declarations *in those headers* -- LAPACKE_dgetrf,
// LAPACKE_dgetri and LAPACKE_dgesv in $OPENBLAS/include/lapacke.h, cblas_dgemv
// in $OPENBLAS/include/cblas.h -- each under #ifdef
// TESSERA_ENABLE_ANNOTATIONS. So this file calls plain LAPACKE/CBLAS with
// their own types and constants and no shadow declarations, and
// tessera_lapack.h carries only the rewrite rule.
//
// NO OPENBLAS REBUILD IS NEEDED, which is the whole point of annotating
// declarations rather than definitions: the attribute attaches when THIS TU is
// compiled and the rewritten call site is here, so libopenblas.so links stock
// and untouched. Same arrangement as MFEM's annotated densemat.hpp against a
// stock libmfem.a, and MPFR's annotated src/mpfr.h against one shared
// annotation-free libmpfr.a. Without the define the headers behave exactly as
// stock, so other software on this machine that includes them is unaffected.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include <cblas.h>
#include <lapacke.h>

#include "tessera_lapack.h"

static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Diagonally dominant, so both paths are well away from singular and the
// pivoting cost is representative rather than pathological. This replaces the
// Householder construction in lapack_inv_solve_bench.c, which exists there to
// pin an exact condition number for the accuracy sweep. Timing does not depend
// on conditioning -- LAPACK's partial-pivoting path is not data-dependent in
// any way that matters -- so nothing is lost here by using the cheap matrix.
// It is also O(n^2) to build rather than O(n^3).
static void build_matrix(double *a, int n) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      a[(size_t)i * n + j] = 0.5 + 0.25 * (double)((i * 7 + j * 3) % 11);
    }
    a[(size_t)i * n + i] += 8.0 * (double)n;
  }
}

// Path A: the pattern the rule matches. getrf factors the copy, getri turns
// those factors into an explicit inverse, gemv multiplies it by x.
static void inv_then_multiply(double *y, double *work, lapack_int *ipiv,
                              const double *a, const double *x, int n) {
  memcpy(work, a, (size_t)n * n * sizeof(double));
  LAPACKE_dgetrf(LAPACK_ROW_MAJOR, n, n, work, n, ipiv);
  LAPACKE_dgetri(LAPACK_ROW_MAJOR, n, work, n, ipiv);
  cblas_dgemv(CblasRowMajor, CblasNoTrans, n, n,
              1.0, work, n, x, 1, 0.0, y, 1);
}

// Path B: what the rule rewrites to, written by hand. dgesv overwrites both
// its matrix and its right-hand side, so both are copies -- which is why this
// pays the same n^2 memcpy as path A and the ratio is not inflated by one arm
// skipping setup the other does.
static void solve_directly(double *y, double *work, lapack_int *ipiv,
                           const double *a, const double *x, int n) {
  memcpy(work, a, (size_t)n * n * sizeof(double));
  memcpy(y, x, (size_t)n * sizeof(double));
  LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, work, n, ipiv, y, 1);
}

static void run(int n, int iterations) {
  size_t nn = (size_t)n * (size_t)n;
  double *a = (double *)malloc(nn * sizeof(double));
  double *work = (double *)malloc(nn * sizeof(double));
  double *x = (double *)malloc((size_t)n * sizeof(double));
  double *y = (double *)malloc((size_t)n * sizeof(double));
  lapack_int *ipiv =
      (lapack_int *)malloc((size_t)n * sizeof(lapack_int));

  build_matrix(a, n);
  for (int i = 0; i < n; ++i) {
    x[i] = 1.0 + (double)i / (double)n;
  }

  // a[0] is toggled each iteration and y[0] folded into a checksum so the two
  // calls cannot be hoisted out of the loop. A bounded toggle rather than an
  // accumulation, so `a` cannot drift toward singular over the run and change
  // the numerics partway through.
  const double base = a[0];
  double checksum_inv = 0.0, checksum_solve = 0.0;

  // One untimed pass each, so neither path pays first-touch page faults or a
  // cold OpenBLAS thread pool -- whichever ran first would otherwise absorb it.
  inv_then_multiply(y, work, ipiv, a, x, n);
  solve_directly(y, work, ipiv, a, x, n);

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    a[0] = base + ((i & 1) ? 1e-6 : 0.0);
    inv_then_multiply(y, work, ipiv, a, x, n);
    checksum_inv += y[0];
  }
  double t1 = now_seconds();

  for (int i = 0; i < iterations; ++i) {
    a[0] = base + ((i & 1) ? 1e-6 : 0.0);
    solve_directly(y, work, ipiv, a, x, n);
    checksum_solve += y[0];
  }
  double t2 = now_seconds();

  const double ms_inv = (t1 - t0) * 1e3 / iterations;
  const double ms_solve = (t2 - t1) * 1e3 / iterations;

  printf("n=%-4d iterations=%-6d inv_ms=%8.4f solve_ms=%8.4f speedup=%5.2fx\n",
         n, iterations, ms_inv, ms_solve,
         ms_solve == 0.0 ? 0.0 : ms_inv / ms_solve);
  // Both paths solve the same system, so these agree to roundoff but not
  // bit-for-bit: different algorithms, and the inverse path is the less
  // accurate of the two. Printed so a build that silently computes something
  // else is visible rather than merely fast.
  printf("n=%-4d checksum_inv=%.17g checksum_solve=%.17g\n",
         n, checksum_inv, checksum_solve);

  free(ipiv);
  free(y);
  free(x);
  free(work);
  free(a);
}

int main(void) {
  // Iteration counts target roughly constant wall time per size rather than a
  // constant count: cost is O(n^3), so a fixed count would make n=64 trivial
  // and n=512 dominate the run.
  const int sizes[] = {64, 128, 256, 512};

  for (int s = 0; s < (int)(sizeof(sizes) / sizeof(sizes[0])); ++s) {
    const int n = sizes[s];
    const double work_per_op = (double)n * (double)n * (double)n;
    int iterations = (int)(4e9 / work_per_op);
    if (iterations < 5) { iterations = 5; }
    run(n, iterations);
  }
  return 0;
}
