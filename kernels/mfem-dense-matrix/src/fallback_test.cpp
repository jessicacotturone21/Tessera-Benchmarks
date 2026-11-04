// Test of both sides of every guarded rule in tessera_mfem_dense_rules.hpp.
//
// The rules carry their size conditions, so a rewritten call site becomes a
// branch: the replacement when the condition holds, the original MFEM call
// when it does not. This test calls a.Invert(), Mult() and MultAtB() -- never
// a replacement directly -- at sizes on both sides of every bound, so that in
// the annotated build each branch of each guard is taken at least once, and
// checks the answer against a reference computed by hand.
//
// It started as the regression test for the old design's recursion bug: a
// fallback written as a plain a.Invert() inside the replacement was itself
// rewritten into a call to the replacement, and every matrix that missed the
// fast path recursed until the stack died. With the condition in the rule the
// else-branch is the original call, marked as already rewritten, so that bug
// cannot recur -- but a guard that took the wrong branch, or a condition that
// admitted a size the replacement cannot handle, would show up here as a wrong
// answer. Still run it under a timeout.
//
// Only meaningful in the annotated build, compiled the way the benchmark's
// annotated arm is (../build.sh builds and runs it as build/fallback_test_annotated).
#include "linalg/densemat.hpp"
#include "tessera_mfem_dense_rules.hpp"

#include <cstdio>
#include <cmath>

using namespace mfem;

// No rule rewrites a bare Invert() any more: the copy-then-invert rule onto
// CalcInverse does not fire yet (see tessera_mfem_dense_rules.hpp), and this test
// inverts in place. Kept as a check that Invert() is left intact.
static const char *invert_path(int) { return "Invert()"; }

// Diagonally dominant, so it is well away from singular and both paths agree
// to near machine precision.
static int check_invert(int n)
{
   DenseMatrix a(n, n), orig(n, n);
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         const real_t v = (i == j) ? 4.0 + 0.1 * i : 0.3 / (1.0 + i + j);
         a(i, j) = v; orig(i, j) = v;
      }

   a.Invert();

   real_t worst = 0.0;
   for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j)
      {
         real_t s = 0.0;
         for (int k = 0; k < n; ++k) { s += orig(i, k) * a(k, j); }
         worst = std::fmax(worst, std::fabs(s - (i == j ? 1.0 : 0.0)));
      }

   const bool ok = worst < 1e-10;
   printf("n=%-3d max|A*inv(A) - I| = %.3e  %-4s  (%s)\n", n, worst,
          ok ? "OK" : "FAIL", invert_path(n));
   return ok ? 0 : 1;
}

// m x n output, contraction k: Mult(b, c, a) with b m x k, c k x n; and
// MultAtB(bt, c, a) with bt k x m. The rules need every operand n x n with
// n = 2 or 3, so only (2, 2, 2) and (3, 3, 3) take kernels::Mult/MultAtB;
// (3, 3, 8) -- ExaConstit's MultAtB shape -- and the rest take the original
// calls, (3, 3, 2) and (3, 2, 3) failing only one operand's check.
static int check_gemm(int m, int n, int k)
{
   DenseMatrix b(m, k), bt(k, m), c(k, n), a(m, n), ref(m, n);
   for (int i = 0; i < m; ++i)
      for (int l = 0; l < k; ++l)
      {
         b(i, l) = 1.0 / (1 + i + l);
         bt(l, i) = b(i, l);
      }
   for (int l = 0; l < k; ++l)
      for (int j = 0; j < n; ++j)
      {
         c(l, j) = (l == j) ? 2.0 : 0.25 / (1 + l * j);
      }

   // Reference computed by hand, so it does not depend on either path.
   for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
      {
         real_t s = 0.0;
         for (int l = 0; l < k; ++l) { s += b(i, l) * c(l, j); }
         ref(i, j) = s;
      }

   real_t worst = 0.0, worst_t = 0.0;
   a = -1.0;
   Mult(b, c, a);
   for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
      {
         worst = std::fmax(worst, std::fabs(a(i, j) - ref(i, j)));
      }

   a = -1.0;                            // MultAtB must overwrite, not add
   MultAtB(bt, c, a);
   for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
      {
         worst_t = std::fmax(worst_t, std::fabs(a(i, j) - ref(i, j)));
      }

   const bool ok = worst < 1e-12 && worst_t < 1e-12;
   printf("%dx%d (k=%d) gemm max|err| = %.3e (Mult) %.3e (MultAtB)  %-4s  (%s)\n",
          m, n, k, worst, worst_t, ok ? "OK" : "FAIL",
          (m == n && n == k && (n == 2 || n == 3)) ? "kernels::Mult/MultAtB"
                                                    : "Mult()/MultAtB()");
   return ok ? 0 : 1;
}

int main()
{
   int rc = 0;

   const int sizes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 20 };
   for (int i = 0; i < (int)(sizeof(sizes) / sizeof(sizes[0])); ++i)
   {
      rc |= check_invert(sizes[i]);
   }

   rc |= check_gemm(2, 2, 2);
   rc |= check_gemm(3, 3, 3);
   rc |= check_gemm(3, 3, 2);
   rc |= check_gemm(3, 2, 3);
   rc |= check_gemm(3, 3, 8);
   rc |= check_gemm(2, 1, 5);
   rc |= check_gemm(4, 3, 3);
   rc |= check_gemm(3, 4, 3);
   rc |= check_gemm(10, 10, 10);

   printf(rc ? "GUARD TEST FAILED\n" : "GUARD TEST PASSED\n");
   return rc;
}
