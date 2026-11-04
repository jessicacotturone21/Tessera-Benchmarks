// Gate experiment: is mfem::CalcInverse actually faster than
// DenseMatrix::Invert() for the 3x3 matrices ExaConstit inverts at every
// quadrature point?
//
// No Tessera involved. This exists purely to decide whether the rewrite
//
//   mfem.invert(x) -> mfem.calc_inverse_inplace(x)
//
// is worth building at all. If CalcInverse does not win here, the whole
// direction should be reconsidered before any annotation work happens.
//
// Why it should win, from linalg/densemat.cpp:674 -- Invert() with
// MFEM_USE_LAPACK does, on every call:
//
//     int *ipiv = new int[width];                 // heap allocation
//     dgetrf_(...)                                // factor
//     dgetri_(..., &qwork, lwork = -1, ...)       // workspace size query
//     work = new real_t[lwork];                   // heap allocation
//     dgetri_(..., work, &lwork, ...)             // actual inverse
//     delete[] work; delete[] ipiv;
//
// Two allocations, two frees, three LAPACK calls -- one of which only asks how
// much scratch space to allocate -- to invert a matrix whose closed-form
// inverse is about thirty flops. The expected win is therefore not a flop-count
// win. It is an allocation and call-overhead win, and it should be large.
//
// Built by ../build.sh with g++ only (build/mfem_invert_gate_gxx): no Tessera arms.

#include "mfem.hpp"

#include <cstdio>
#include <cmath>
#include <sys/time.h>

using namespace mfem;

static double now_seconds(void)
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Allocation-free in-place inverse, valid for n <= 3.
//
// The stack buffer is load-bearing, not a micro-optimization. Invert()'s cost
// is dominated by its two heap allocations, so a helper that allocates its own
// temporary would give most of the win straight back and the measurement would
// understate the rewrite. DenseMatrix(real_t*, int, int) wraps external
// storage without taking ownership, so nothing here allocates or frees.
//
// Note CalcInverse asserts Height() <= 3 and its switch has no default case:
// above 3x3 it silently leaves the output untouched in a release build. This
// helper inherits that restriction, which is why the shipping form of the
// rewrite needs a size guard rather than an unconditional replacement.
static void CalcInverseInPlace(DenseMatrix &a)
{
   real_t buf[9];
   DenseMatrix tmp(buf, a.Height(), a.Width());
   CalcInverse(a, tmp);

   const int n = a.Height() * a.Width();
   real_t *d = a.Data();
   for (int i = 0; i < n; ++i) { d[i] = buf[i]; }
}

// A well-conditioned symmetric 3x3 standing in for a deformation gradient.
static void reset_matrix(real_t *work, int iter)
{
   static const real_t src[9] = { 4.0, 1.0, 0.0,
                                  1.0, 3.0, 1.0,
                                  0.0, 1.0, 2.0 };
   for (int k = 0; k < 9; ++k) { work[k] = src[k]; }

   // Bounded per-iteration perturbation so the optimizer cannot treat the
   // inversion as loop-invariant and hoist it, and so the matrix cannot drift
   // toward singular over millions of iterations.
   work[0] = src[0] + ((iter & 1) ? 1e-6 : 0.0);
}

static double bench(int iterations, bool use_calc_inverse)
{
   real_t work[9];
   DenseMatrix m(work, 3, 3);
   double checksum = 0.0;

   double t0 = now_seconds();
   for (int i = 0; i < iterations; ++i)
   {
      reset_matrix(work, i);
      if (use_calc_inverse) { CalcInverseInPlace(m); }
      else                  { m.Invert(); }
      checksum += work[0];
   }
   double t1 = now_seconds();

   printf("%-18s iterations=%d elapsed=%.4f s  ns_per_call=%.1f  checksum=%.12g\n",
          use_calc_inverse ? "CalcInverse" : "Invert",
          iterations, t1 - t0, (t1 - t0) * 1e9 / iterations, checksum);

   return t1 - t0;
}

// Confirms the two paths compute the same inverse, so any speed difference is
// not being bought with a different answer.
static void check_agreement(void)
{
   real_t wa[9], wb[9];
   DenseMatrix a(wa, 3, 3), b(wb, 3, 3);

   reset_matrix(wa, 0);
   reset_matrix(wb, 0);

   a.Invert();
   CalcInverseInPlace(b);

   real_t max_diff = 0.0;
   for (int i = 0; i < 9; ++i)
   {
      real_t d = std::fabs(wa[i] - wb[i]);
      if (d > max_diff) { max_diff = d; }
   }
   printf("agreement: max abs difference between the two inverses = %.3e\n\n",
          (double) max_diff);
}

int main(int argc, char *argv[])
{
   const int iterations = (argc > 1) ? atoi(argv[1]) : 5000000;

   check_agreement();

   // Warm up so neither arm pays first-touch page faults or i-cache misses
   // that the other does not.
   bench(100000, false);
   bench(100000, true);
   printf("--- warmup above, measurement below ---\n\n");

   double t_invert = bench(iterations, false);
   double t_calc   = bench(iterations, true);

   printf("\nspeedup = %.2fx\n", t_invert / t_calc);
   return 0;
}
