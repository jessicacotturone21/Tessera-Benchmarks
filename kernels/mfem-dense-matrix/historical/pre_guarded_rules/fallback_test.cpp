// Regression test for CalcInverseInPlace's fallback path.
//
// This exists because of a specific bug. The rewrite
// mfem.invert(x) -> mfem.calc_inverse_inplace(x) is applied greedily across
// the whole module, including the body of the op it rewrites onto, so a
// fallback written as a plain a.Invert() became a call to its own caller.
// Every matrix that missed the fast path recursed until the stack died --
// exactly the inputs the guard existed to protect, and invisible in the
// benchmark, whose matrices are all 3x3 by construction.
//
// The bug only exists in the annotated build, so this test is only meaningful
// when compiled the same way the benchmark's annotated arm is:
//
//   RC=/home/jessicacotturone21/Reactant/enzyme/bazel-bin
//   $RC/reactant-clang -resource-dir=$RC/reactant-clang-resource \
//       -fplugin=$RC/libClangReactant-24.so -mllvm -reactant-backend=cpu \
//       -fno-exceptions -O2 -std=c++17 \
//       -DMFEM_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS \
//       -I/mnt2/jessicacotturone21/mfem -I. -c fallback_test.cpp -o fallback_test.o
//   g++ fallback_test.o tessera_wrappers_annot.o -L$MFEM -lmfem \
//       -L$OPENBLAS/lib -lopenblas -Wl,-rpath,$OPENBLAS/lib -lrt -lm -o fallback_test
//
// Built against a broken fallback it does not fail -- it hangs. Run it under a
// timeout.
#include "linalg/densemat.hpp"
#include "tessera_optimizations.hpp"

#include <cstdio>
#include <cmath>

using namespace mfem;

// Diagonally dominant, so it is well away from singular and both arms agree to
// near machine precision.
//
// The sweep MUST cross n = 15. CalcInverseInPlace now has three tiers -- closed
// form for n <= 3, stack LUFactors for 4 <= n <= 15, and InvertNoRewrite above
// that -- and only the third one is the recursion hazard this file exists to
// catch. When the middle tier was added, this test still swept n = 1..8 and so
// stopped touching InvertNoRewrite entirely: it passed while testing nothing it
// was written to test, and still printed "(fallback)" for n = 4..8, which by
// then went through the stack tier. If a tier boundary moves again, move this
// sweep with it.
static int check(int n)
{
   DenseMatrix a(n, n), orig(n, n);
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         const real_t v = (i == j) ? 4.0 + 0.1 * i : 0.3 / (1.0 + i + j);
         a(i, j) = v; orig(i, j) = v;
      }

   CalcInverseInPlace(a);

   real_t worst = 0.0;
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         real_t s = 0.0;
         for (int k = 0; k < n; ++k) { s += orig(i, k) * a(k, j); }
         worst = std::fmax(worst, std::fabs(s - (i == j ? 1.0 : 0.0)));
      }

   // Name the tier actually taken, so a passing run states which paths it
   // covered rather than leaving that to be inferred from the bounds.
   const char *tier = (n <= 3)  ? "closed form"
                      : (n <= TESSERA_INVERT_STACK_MAX ? "stack LU"
                                                       : "InvertNoRewrite");

   const bool ok = worst < 1e-10;
   printf("n=%-3d max|A*inv(A) - I| = %.3e  %-4s  (%s)\n", n, worst,
          ok ? "OK" : "FAIL", tier);
   return ok ? 0 : 1;
}

// The gemm rules have their own fallbacks -- MultNoRewrite and MultAtBNoRewrite
// -- carrying exactly the recursion hazard InvertNoRewrite does, and reached
// only when the deal.II threshold (n*m*k > 300) sends the call to real gemm. So
// this must test sizes on BOTH sides of 300 or the fallbacks go unexercised, the
// same way the InvertNoRewrite path did when the stack-LU tier was added.
//
// n = 3: 3*3*3 = 27, small path. n = 10: 10*10*10 = 1000, fallback path.
static int check_gemm(int n)
{
   DenseMatrix b(n, n), c(n, n), a(n, n), ref(n, n);
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         b(i, j) = 1.0 / (1 + i + j);
         c(i, j) = (i == j) ? 2.0 : 0.25 / (1 + i * j);
      }

   // Reference computed by hand, so it does not depend on either path.
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         real_t s = 0.0;
         for (int k = 0; k < n; ++k) { s += b(i, k) * c(k, j); }
         ref(i, j) = s;
      }

   Mult(b, c, a);                       // rewritten to MultSmall when annotated
   real_t worst = 0.0;
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         worst = std::fmax(worst, std::fabs(a(i, j) - ref(i, j)));
      }

   // A^t * B against a hand reference too.
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         real_t s = 0.0;
         for (int k = 0; k < n; ++k) { s += b(k, i) * c(k, j); }
         ref(i, j) = s;
      }
   MultAtB(b, c, a);                    // rewritten to MultAtBSmall when annotated
   real_t worst_t = 0.0;
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         worst_t = std::fmax(worst_t, std::fabs(a(i, j) - ref(i, j)));
      }

   const bool ok = worst < 1e-12 && worst_t < 1e-12;
   printf("n=%-3d gemm max|err| = %.3e (Mult) %.3e (MultAtB)  %-4s  (%s)\n",
          n, worst, worst_t, ok ? "OK" : "FAIL",
          (n * n * n <= 300) ? "small kernels" : "Mult/MultAtBNoRewrite");
   return ok ? 0 : 1;
}

int main()
{
   int rc = 0;

   // 1..8 covers the closed-form and stack-LU tiers; 15 and 16 straddle the
   // boundary; 17 and 20 land in InvertNoRewrite, which is the path whose
   // recursion this test exists to catch. Built against a broken fallback the
   // last two hang rather than fail, so run under a timeout.
   const int sizes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 20 };
   for (int i = 0; i < (int)(sizeof(sizes) / sizeof(sizes[0])); ++i)
   {
      rc |= check(sizes[i]);
   }

   // 3 takes the copied small kernels, 10 takes Mult/MultAtBNoRewrite.
   rc |= check_gemm(3);
   rc |= check_gemm(10);

   printf(rc ? "FALLBACK TEST FAILED\n" : "FALLBACK TEST PASSED\n");
   return rc;
}
