// Benchmark for the optimization:
//   blas.matvec(y, lapack.inv(a, n1), x, n2) -> lapack.solve(y, a, x, n2)
//
// i.e. inv(A) @ b  ->  solve(A, b), the classic "don't invert that matrix"
// anti-pattern. Compare the annotated build against the baseline the same way
// the mpfr and eigen benchmarks do.
//
// How this differs from eigen_inv_bench.cpp, and why the numbers read
// differently:
//
//   1. The eigen rule deletes both calls outright, so its speedup ratio is
//      close to meaningless and only absolute ns_per_op is informative. This
//      rule replaces real work with less real work -- both arms still do an
//      O(n^3) factorization -- so the *ratio* is the number to report. Expect
//      it to grow with n and settle near the flop ratio: forming the inverse
//      costs ~2n^3 (getrf ~2/3 n^3, then getri ~4/3 n^3) plus a 2n^2 matvec,
//      against ~2/3 n^3 for a direct solve. That is a ~3x asymptote.
//
//   2. Accuracy moves the *same* direction as speed here, which is unusual and
//      is the more interesting half of the result. Forming an explicit inverse
//      and multiplying is both slower and less accurate than a direct solve.
//      The rewrite is a strict improvement on both axes -- there is no
//      tradeoff to argue about.
//
// Swept along two axes, unlike the eigen benchmark:
//   - size, for timing: the win is a flop-count win, so it grows with n and a
//     single size would understate or overstate it.
//   - condition number, for accuracy: timing is flat in conditioning (LAPACK's
//     partial-pivoting path is not data-dependent in any way that matters),
//     so conditioning is purely an accuracy axis.
//
// Build:
//
//   cc -O2 -c tessera_lapack.c -o tessera_lapack.o          # no annotations
//   reactant-clang <REACTANT_FLAGS> -DTESSERA_ENABLE_ANNOTATIONS
//       -c lapack_inv_solve_bench.c -o lapack_inv_solve_bench.o
//   reactant-clang <REACTANT_FLAGS> lapack_inv_solve_bench.o tessera_lapack.o
//       -llapacke -lopenblas -lm -o lapack_inv_solve_bench
//
// (the last two are single commands each, wrapped for width)
//
// For the baseline arm, drop -DTESSERA_ENABLE_ANNOTATIONS from the benchmark
// TU only. tessera_lapack.o is byte-identical between arms, so any difference
// is attributable to the rewrite.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "tessera_lapack.h"

static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Builds A = H D H with H = I - 2vv^T a Householder reflector and D diagonal
// with entries spanning [1, cond], generalizing build_matrix() from
// eigen_inv_bench.cpp to n dimensions. H is orthogonal and symmetric, so A is
// symmetric with condition number exactly `cond`, and its singular values are
// spread evenly in log across the range rather than clustered at the ends.
//
// Symmetry also removes any row-major/column-major ambiguity: the wrappers use
// LAPACK_ROW_MAJOR throughout, but for a symmetric matrix a layout mistake
// could not silently transpose the problem, so the benchmark cannot be
// measuring a different matrix than it thinks.
//
// Built via H*(D*H) rather than the naive triple loop: the latter is O(n^4)
// and dominates total runtime by n=256.
static void build_matrix(double *a, int n, double cond) {
  double *v = (double *)malloc((size_t)n * sizeof(double));
  double *dh = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
  double nrm = 0.0;

  for (int i = 0; i < n; ++i)
    v[i] = (double)(i + 1);
  for (int i = 0; i < n; ++i)
    nrm += v[i] * v[i];
  nrm = sqrt(nrm);
  for (int i = 0; i < n; ++i)
    v[i] /= nrm;

  // dh = D * H, where D[k] spans [1, cond] evenly in log.
  for (int k = 0; k < n; ++k) {
    double dk = pow(cond, (n == 1) ? 0.0 : (double)k / (double)(n - 1));
    for (int j = 0; j < n; ++j) {
      double h_kj = (k == j ? 1.0 : 0.0) - 2.0 * v[k] * v[j];
      dh[(size_t)k * n + j] = dk * h_kj;
    }
  }

  // a = H * dh
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      double sum = 0.0;
      for (int k = 0; k < n; ++k) {
        double h_ik = (i == k ? 1.0 : 0.0) - 2.0 * v[i] * v[k];
        sum += h_ik * dh[(size_t)k * n + j];
      }
      a[(size_t)i * n + j] = sum;
    }
  }

  free(dh);
  free(v);
}

// Relative residual ||A x - b|| / ||b||, the standard backward-error measure
// for a linear solve. This is what separates the two arms numerically.
static double rel_residual(const double *a, const double *x, const double *b,
                           int n) {
  double num = 0.0, den = 0.0;
  for (int i = 0; i < n; ++i) {
    double ax = 0.0;
    for (int j = 0; j < n; ++j)
      ax += a[(size_t)i * n + j] * x[j];
    double r = ax - b[i];
    num += r * r;
    den += b[i] * b[i];
  }
  num = sqrt(num);
  den = sqrt(den);
  return den == 0.0 ? num : num / den;
}

// The sequence the rule matches. Kept in one function so both the timing and
// accuracy passes exercise identical code, and so there is exactly one place
// where the rewrite either fires or does not.
//
// `work` receives a fresh copy of `a` because tsr_inv overwrites its argument
// in place. That copy stays in both arms -- it is outside the matched pattern,
// so the rewritten arm pays for it too. It is O(n^2) against an O(n^3) kernel
// and does not distort the ratio.
static void inv_then_multiply(double *y, double *work, const double *a,
                              const double *x, int n) {
  memcpy(work, a, (size_t)n * n * sizeof(double));
  tsr_inv(work, n);
  tsr_matvec(y, work, x, n);
}

static void run_timing(int n, double cond, int iterations) {
  size_t nn = (size_t)n * (size_t)n;
  double *a = (double *)malloc(nn * sizeof(double));
  double *work = (double *)malloc(nn * sizeof(double));
  double *x = (double *)malloc((size_t)n * sizeof(double));
  double *y = (double *)malloc((size_t)n * sizeof(double));

  build_matrix(a, n, cond);
  for (int i = 0; i < n; ++i)
    x[i] = 1.0 + (double)i / (double)n;

  // `a` is perturbed each iteration and `y` folded into a checksum, for the
  // same reason as in eigen_inv_bench.cpp: without a real dependency chain the
  // optimizer may hoist the whole computation out of the loop, and the arms
  // would no longer be measuring the same thing. The perturbation is a bounded
  // toggle rather than an accumulation so `a` cannot drift toward singular
  // over the run and change the numerics partway through.
  const double base = a[0];
  double checksum = 0.0;

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    a[0] = base + ((i & 1) ? 1e-6 : 0.0);
    inv_then_multiply(y, work, a, x, n);
    checksum += y[0];
  }
  double t1 = now_seconds();

  printf("n=%d cond=%.0e elapsed_seconds=%.6f iterations=%d "
         "ms_per_op=%.4f\n",
         n, cond, t1 - t0, iterations, (t1 - t0) * 1e3 / iterations);
  printf("n=%d cond=%.0e checksum=%.17g\n", n, cond, checksum);

  free(y);
  free(x);
  free(work);
  free(a);
}

// Reports the backward error of whichever path this build took. Unlike the
// timing pass there is nothing to compare within a single run -- the two arms
// are two separate builds, so compare this line across the annotated and
// baseline outputs.
static void run_accuracy(int n, double cond) {
  size_t nn = (size_t)n * (size_t)n;
  double *a = (double *)malloc(nn * sizeof(double));
  double *work = (double *)malloc(nn * sizeof(double));
  double *x = (double *)malloc((size_t)n * sizeof(double));
  double *y = (double *)malloc((size_t)n * sizeof(double));

  build_matrix(a, n, cond);
  for (int i = 0; i < n; ++i)
    x[i] = 1.0 + (double)i / (double)n;

  inv_then_multiply(y, work, a, x, n);

  printf("n=%d cond=%.0e rel_residual=%.6e\n", n, cond,
         rel_residual(a, y, x, n));

  free(y);
  free(x);
  free(work);
  free(a);
}

int main(void) {
  // Iteration counts target roughly constant wall time per point rather than a
  // constant count: cost is O(n^3), so a fixed count would make the small
  // sizes trivial and the large ones dominate the run.
  const int sizes[] = {64, 128, 256, 512};
  const int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

  const double conds[] = {1e0, 1e3, 1e6, 1e9, 1e12};
  const int n_conds = (int)(sizeof(conds) / sizeof(conds[0]));

  // Timing: sweep size at a benign condition number.
  for (int i = 0; i < n_sizes; ++i) {
    int n = sizes[i];
    double work_per_op = (double)n * (double)n * (double)n;
    int iterations = (int)(2e9 / work_per_op);
    if (iterations < 3)
      iterations = 3;
    run_timing(n, 1e3, iterations);
  }

  // Accuracy: sweep conditioning at a fixed, moderate size.
  for (int i = 0; i < n_conds; ++i)
    run_accuracy(256, conds[i]);

  return 0;
}
