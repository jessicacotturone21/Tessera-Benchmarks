// Does the stack-LUFactors tier actually pay off through the rewrite, in the
// arms that matter?
//
// mfem_invert_tiers.cpp answered "is the tier faster than Invert()" by calling
// two hand-written helpers in one binary under g++. That is a gate experiment,
// not a rewrite measurement, and it cannot answer the question this file asks,
// for two reasons:
//
//   1. It never exercises the rewrite. Both arms are hand-written, so nothing
//      confirms the rule fires or that CalcInverseInPlace's runtime size
//      dispatch costs what the hand-written version costs.
//
//   2. It was measured under g++, and the tier's replacement code -- a copy loop
//      plus LUFactors::GetInverseMatrix, which is a hand-written triangular
//      inversion with no LAPACK path -- is exactly the kind of small-matrix loop
//      code the reactant-clang arms were compiling ~3.4x worse than g++ until
//      -march=native was added to the build. A g++ number does not transfer.
//
// So this file calls a.Invert() and nothing else. The annotations decide whether
// that becomes CalcInverseInPlace:
//
//   rcbase     reactant-clang, no annotation defines -> real Invert(), LAPACK
//   annotated  reactant-clang, annotations on        -> CalcInverseInPlace
//
// which makes rcbase-vs-annotated the honest measure of what the rewrite is
// worth per size, with the compiler held fixed.
//
// Sizes straddle both tier boundaries so one run shows all three regimes:
// n <= 3 closed form, 4..15 stack LU, > 15 InvertNoRewrite (expect ~1.00x there,
// and that row doubles as a control -- if it deviates much from 1.0 something is
// wrong with the harness rather than with the tier).
//
// Build with build_mfem_tessera_bench.sh, which also compiles and links
// tessera_wrappers.cpp:
//
//   ./build_mfem_tessera_bench.sh mfem_invert_tiers_rewrite.cpp rcbase
//   ./build_mfem_tessera_bench.sh mfem_invert_tiers_rewrite.cpp annotated
//
// Note the script names its outputs by MODE, not by source, so building this
// overwrites kernel_rcbase / kernel_annot from mfem_defgrad_kernel.cpp. Use
// BENCH_DIR to keep them apart.

// Only densemat.hpp, not mfem.hpp: the latter pulls in general/zstr.hpp, which
// uses throw and cannot be compiled with the -fno-exceptions that reactant-clang
// requires.
#include "linalg/densemat.hpp"
#include "tessera_optimizations.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <sys/time.h>

using namespace mfem;

static double now_seconds()
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Diagonally dominant so every size stays well away from singular over millions
// of iterations, and perturbed per iteration so the inversion cannot be hoisted
// out of the loop as invariant.
static void reset_matrix(real_t *w, int n, int iter)
{
   for (int j = 0; j < n; ++j)
   {
      for (int i = 0; i < n; ++i)
      {
         w[i + j * n] = (i == j) ? (real_t)(2 * n + (i % 3))
                                 : (real_t)(-1.0 / (1 + std::abs(i - j)));
      }
   }
   w[0] += (iter & 1) ? 1e-8 : 0.0;
}

int main(int argc, char *argv[])
{
   const int reps = (argc > 1) ? atoi(argv[1]) : 200000;

   const int sizes[] = { 2, 3, 4, 6, 8, 10, 12, 15, 16, 20 };
   const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

   // Whichever arm this is, the source is identical; only the annotations
   // differ. Print which build it is so paired runs cannot be mixed up.
#ifdef TESSERA_ENABLE_ANNOTATIONS
   const char *arm = "annotated";
#else
   const char *arm = "rcbase";
#endif
   printf("arm=%s reps=%d\n", arm, reps);
   printf("%5s %14s %14s   %s\n", "n", "ns_per_call", "checksum", "tier");

   for (int s = 0; s < nsizes; ++s)
   {
      const int n = sizes[s];
      real_t *w = new real_t[(size_t) n * n];
      DenseMatrix a(w, n, n);

      // Untimed warm pass.
      reset_matrix(w, n, 0);
      a.Invert();

      double checksum = 0.0;
      double t0 = now_seconds();
      for (int r = 0; r < reps; ++r)
      {
         reset_matrix(w, n, r);
         a.Invert();          // <-- the only call. Annotations rewrite this.
         checksum += w[0];
      }
      double t1 = now_seconds();

      const char *tier = (n <= 3) ? "closed form"
                         : (n <= TESSERA_INVERT_STACK_MAX ? "stack LU"
                                                          : "InvertNoRewrite");

      printf("%5d %14.1f %14.6f   %s\n",
             n, (t1 - t0) * 1e9 / reps, checksum, tier);

      delete[] w;
   }

   return 0;
}
