// Size sweep for the three tiers of the mfem.invert rewrite.
//
// mfem_invert_gate.cpp answered "does CalcInverse beat Invert at 3x3" (yes,
// ~6-8x). This answers the two questions that one could not, because it is
// hardcoded to 3x3:
//
//   1. What does the stack-LUFactors tier buy over Invert() for 4 <= n <= 15 --
//      the band where CalcInverse cannot be used (it asserts Height() <= 3) and
//      where, before that tier existed, the rewrite measured 1.00x?
//
//   2. Is 15 the right upper bound? It is deal.II's number
//      (FullMatrix::gauss_jordan gates getrf+getri on n_cols() > 15), inherited
//      rather than measured here. If stack-LUFactors keeps winning past 15, the
//      bound should be higher and that is a finding about MFEM's
//      GetInverseMatrix rather than about deal.II.
//
// WHAT THE TWO PATHS ARE
//
//   Invert()          new int[n], getrf, getri size query, new real_t[lwork],
//                     getri.  Two allocations, three LAPACK calls.
//
//   stack-LUFactors   copy in, LUFactors(buf, ipiv) on stack storage, Factor
//                     (getrf under LAPACK), GetInverseMatrix.  No allocations,
//                     no size query, and GetInverseMatrix carries no
//                     MFEM_USE_LAPACK gate at all -- it is a hand-written
//                     triangular inversion in every build.
//
// So this measures allocation-plus-dispatch elimination, and above some n it
// also measures MFEM's hand-written inversion against LAPACK's blocked getri.
// Those two effects pull in opposite directions as n grows, which is what makes
// the crossover worth locating rather than assuming.
//
// Both paths are timed on identical input and their results compared, so a
// speed difference cannot be bought with a different answer. Agreement is at
// roundoff rather than bit-identical: different algorithms.
//
// Built by ../build.sh with g++ only (build/mfem_invert_tiers_gxx): no Tessera arms.
//
// Usage: mfem_invert_tiers [seconds_per_size]

#include "mfem.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <sys/time.h>

using namespace mfem;

// Sized for the largest n swept, not for the shipping tier's bound -- this file
// deliberately probes past 15 to locate the crossover.
static const int MAXN = 128;

static double now_seconds()
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Diagonally dominant, so both paths are well away from singular at every size
// and the pivoting cost is representative rather than pathological.
static void reset_matrix(real_t *w, int n, int iter)
{
   for (int j = 0; j < n; ++j)
   {
      for (int i = 0; i < n; ++i)
      {
         w[i + j * n] = (i == j) ? (real_t)(2 * n + (i % 3))
                                 : (real_t) (-1.0 / (1 + std::abs(i - j)));
      }
   }
   // Bounded perturbation so the inversion cannot be hoisted as loop-invariant.
   w[0] += (iter & 1) ? 1e-8 : 0.0;
}

// The tier as it appears in tessera_mfem_dense_rules.hpp, with the bound widened so
// this file can probe past it.
static void InvertStackLU(DenseMatrix &a)
{
   const int n = a.Height();
   real_t buf[MAXN * MAXN];
   int    ipiv[MAXN];

   const real_t *src = a.Data();
   for (int i = 0; i < n * n; ++i) { buf[i] = src[i]; }

   LUFactors lu(buf, ipiv);
   if (!lu.Factor(n)) { mfem_error("InvertStackLU: singular"); }
   lu.GetInverseMatrix(n, a.Data());
}

int main(int argc, char *argv[])
{
   const double budget = (argc > 1) ? atof(argv[1]) : 0.35;

   const int sizes[] = { 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 32, 48, 64, 96, 128 };
   const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

   printf("%5s %12s %12s %9s %11s   %s\n",
          "n", "Invert (ns)", "stackLU (ns)", "ratio", "max|diff|", "tier");

   for (int s = 0; s < nsizes; ++s)
   {
      const int n = sizes[s];

      std::vector<real_t> wa((size_t) n * n), wb((size_t) n * n);
      DenseMatrix a(wa.data(), n, n), b(wb.data(), n, n);

      // Calibrate iteration count to the time budget so small n get enough
      // repetitions to resolve and large n do not run for minutes.
      int iters = 64;
      for (;;)
      {
         double t0 = now_seconds();
         for (int i = 0; i < iters; ++i) { reset_matrix(wa.data(), n, i); a.Invert(); }
         double el = now_seconds() - t0;
         if (el > budget * 0.5 || iters > (1 << 24)) { break; }
         iters *= 4;
      }

      // Warm both paths before timing either.
      reset_matrix(wa.data(), n, 0); a.Invert();
      reset_matrix(wb.data(), n, 0); InvertStackLU(b);

      double t0 = now_seconds();
      for (int i = 0; i < iters; ++i) { reset_matrix(wa.data(), n, i); a.Invert(); }
      double t1 = now_seconds();

      double t2 = now_seconds();
      for (int i = 0; i < iters; ++i) { reset_matrix(wb.data(), n, i); InvertStackLU(b); }
      double t3 = now_seconds();

      // Same input, so the two results must agree to roundoff.
      reset_matrix(wa.data(), n, 0); a.Invert();
      reset_matrix(wb.data(), n, 0); InvertStackLU(b);
      real_t maxdiff = 0.0;
      for (int i = 0; i < n * n; ++i)
      {
         const real_t d = std::fabs(wa[i] - wb[i]);
         if (d > maxdiff) { maxdiff = d; }
      }

      const double ns_inv = (t1 - t0) * 1e9 / iters;
      const double ns_slu = (t3 - t2) * 1e9 / iters;

      const char *tier = (n <= 3) ? "closed-form handles this"
                         : (n <= 15 ? "stack-LU tier" : "falls back to Invert");

      printf("%5d %12.1f %12.1f %8.2fx %11.2e   %s\n",
             n, ns_inv, ns_slu, ns_inv / ns_slu, (double) maxdiff, tier);
   }

   return 0;
}
