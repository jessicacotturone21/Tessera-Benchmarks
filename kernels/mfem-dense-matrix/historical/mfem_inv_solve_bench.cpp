// Benchmark for the optimization:
//   mfem.mult(mfem.invert(a), b, x)  ->  mfem.linear_solve(a, b, x)
//
// i.e. inv(A) @ B -> solve(A, B), the "don't invert that matrix" anti-pattern,
// expressed over MFEM's DenseMatrix.
//
// WHY MFEM AND NOT LAPACK
//
// This rewrite was first attempted directly on LAPACKE/CBLAS -- see
// ../lapack_inv_solve_simple.c, which measures the headroom at 2.5x-2.8x under
// plain gcc. It cannot be built there. Tessera's :byref marks "one object of
// statically known size", and raising round-trips such an operand through an
// alloca of that size. LAPACK's `a` is a pointer to an n-by-n array whose
// extent is a *different argument*, so raising emits `alloca double`, copies
// one element, and hands that to dgetrf as an n-by-n matrix. The annotated
// binary segfaults inside LAPACKE_dge_nancheck. The annotation grammar has no
// way to say "array whose length is argument k", and that is the blocker.
//
// DenseMatrix does not have this problem: it is a single object, so :byref
// means what it says. That is the whole reason this file exists -- the same
// rewrite, hosted where the annotation language can already express it.
//
// WHY THE RULE AND THE HELPER LIVE HERE RATHER THAN IN tessera_optimizations.hpp
//
// Two reasons, the second load-bearing. The rule is unproven, and every
// consumer of that header would inherit it. And it would compete with that
// header's `mfem.mult(b, c, a) -> mfem.mult_small(b, c, a)`: both match the
// same mfem::Mult call, this rule needs the whole invert-then-mult chain, and
// if mult_small fires first the chain is gone. The defgrad kernel -- the
// headline result -- depends on the mfem.mult rule behaving exactly as it does
// today, so a competitor does not belong in the shared header until the
// interaction is characterised. Note this file therefore does NOT include
// tessera_optimizations.hpp; it is deliberately the only rule in scope.
//
// WHAT TO EXPECT, AND HOW IT DIFFERS FROM THE Invert() REWRITE
//
// mfem.invert -> calc_inverse_inplace is an *overhead* win: it deletes heap
// allocations and a workspace-size query, so it pays most at n = 3 (3.50x) and
// decays to nothing by n = 16. This rule is a *flop-count* win -- ~2n^3 to
// form an inverse and multiply, against ~2/3 n^3 to factor and solve -- so it
// should behave the opposite way and grow with n toward ~3x. Sizes are swept
// well past n = 15 for exactly that reason.
//
// HOW TO READ THE RATIO IN EACH ARM
//
//   g++ / rcbase : path A really is inv-then-multiply, so the ratio is the
//                  headroom the rewrite is chasing.
//   annotated    : if the rewrite fired, path A *is* a linear_solve call, so
//                  the ratio collapses toward 1.0. That collapse is the
//                  clearest single-number check that the rule matched.
//
// Build with build_mfem_tessera_bench.sh, which takes the arm as its second
// argument. Unlike the other MFEM benchmarks this one does not need
// tessera_wrappers.cpp -- LinearSolveDirect has no fallback path, so there is
// nothing to escape to -- but the script compiles and links it regardless,
// which is harmless.

// Only densemat.hpp, not the umbrella mfem.hpp: the latter pulls in
// general/zstr.hpp, which uses throw/try and cannot be compiled with the
// -fno-exceptions that reactant-clang requires. See mfem_defgrad_kernel.cpp.
#include "linalg/densemat.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <sys/time.h>

using namespace mfem;

// ---------------------------------------------------------------------------
// The replacement op.
// ---------------------------------------------------------------------------
//
// NO FALLBACK, AND THAT IS THE DESIGN. CalcInverseInPlace needs
// InvertNoRewrite because its fast paths genuinely cap out -- closed form at
// n <= 3, stack LU at n <= 15 -- so above that it must reach the real
// Invert(). This op has no such ceiling: an LU factor-and-solve handles every
// square matrix at every size, and Invert() accepts nothing else. The
// replacement is total, no path here forms an inverse, and the recursion
// hazard that motivates tessera_wrappers.cpp does not arise.
//
// A HELPER IS STILL REQUIRED, though, and that is not gold-plating. A rule's
// right-hand side must be one annotated call. MFEM has no free function
// shaped (const DenseMatrix&, const DenseMatrix&, DenseMatrix&) that solves:
// LinearSolve() takes a real_t* and a bool return, and DenseMatrixInverse
// needs a construction plus a method call, which is two operations. This is
// the same reason tessera_optimizations.hpp ships implementations at all --
// "the rules here rewrite onto helpers that do not exist in MFEM".
//
// WHEN THE REWRITE IS VALID. The baseline leaves the inverse in the matrix it
// inverted; this never computes one. The rewrite is therefore sound exactly
// when that inverse is dead after the multiply -- the same liveness condition
// the mul+add -> fma rule needs. A caller that reads the matrix back expecting
// inv(a) gets the original instead. Tessera cannot see that today: `a` is
// declared a plain read, which is honest about this function and silent about
// the pattern it replaces.
//
// Singular input aborts via Factor()'s zero-pivot return, which MATCHES
// Invert() -- it turns dgetrf's nonzero info into mfem_error("Error in
// DGETRF"). So unlike the CalcInverseInPlace rewrite, this one does not trade
// a loud abort for a quiet NaN.
#ifdef TESSERA_ENABLE_ANNOTATIONS
__attribute__((tessera_op("mfem.linear_solve(a:val=in, b:val=in, x:val=inout)")))
#endif
void LinearSolveDirect(const DenseMatrix &a, const DenseMatrix &b,
                       DenseMatrix &x)
{
   // DenseMatrixInverse is misleadingly named: it stores LU factors and never
   // forms an explicit inverse. The constructor factors, and Mult is literally
   // `X = B; factors->Solve(width, X.Width(), X.Data())` (densemat.cpp). So
   // this is a factor-and-solve, which is the whole point of the rewrite.
   //
   // An earlier version of this helper hand-rolled the same thing over
   // LUFactors with a stack buffer for n <= 15. It was dropped: it
   // reimplemented maintained MFEM code, and the stack tier belongs to the
   // Invert() rewrite's problem (allocation overhead at small n), not to this
   // one (flop count, which grows with n). The two rewrites divide the space,
   // and the cost of that division shows up as a weaker small-n number here.
   DenseMatrixInverse lu(a);
   lu.Mult(b, x);
}

// DOES NOT FIRE (2026-09-30, after moving the annotations to :val= syntax).
// tessera-apply-pdl refuses it at both sites: "the matched call to
// 'mfem.invert' has side effects and its results are also used outside the
// matched expression". Invert() is this:val=inout, so its result is stored back
// into the matrix, and dropping it would change what that matrix holds. Here
// that is real -- ainv is the caller's -- but the refusal is the same when
// ainv is a local temporary that nothing reads again (tried: `DenseMatrix
// ainv(a); ainv.Invert(); Mult(ainv, b, x);`), since tessera does not know the
// store is dead before the destructor. Firing needs that liveness fact.
#ifdef TESSERA_ENABLE_ANNOTATIONS
#pragma optimize "mfem.mult(mfem.invert(a), b, x) -> mfem.linear_solve(a, b, x)"
#endif

static double now_seconds()
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Diagonally dominant, so both paths stay well away from singular at every
// size and the pivoting cost is representative rather than pathological.
static void build_matrix(DenseMatrix &a, int n)
{
   for (int j = 0; j < n; ++j)
   {
      for (int i = 0; i < n; ++i)
      {
         a(i, j) = 0.5 + 0.25 * (real_t)((i * 7 + j * 3) % 11);
      }
      a(j, j) += 8.0 * (real_t) n;
   }
}

// Path A: the pattern the rule matches. The copy is not overhead the rewrite
// gets to skip -- Invert() works in place, so any correct caller of this
// pattern already makes it, and it stays in both arms.
static void inv_then_multiply(const DenseMatrix &a, const DenseMatrix &b,
                              DenseMatrix &x, DenseMatrix &ainv)
{
   ainv = a;
   ainv.Invert();
   Mult(ainv, b, x);
}

static void run(int n, int iterations)
{
   DenseMatrix a(n, n), ainv(n, n), b(n, 1), x(n, 1);

   build_matrix(a, n);
   for (int i = 0; i < n; ++i) { b(i, 0) = 1.0 + (real_t) i / (real_t) n; }

   // a(0,0) is toggled each iteration and x(0,0) folded into a checksum so
   // neither call can be hoisted out of its loop. A bounded toggle rather than
   // an accumulation, so `a` cannot drift toward singular over the run.
   const real_t base = a(0, 0);
   double checksum_inv = 0.0, checksum_solve = 0.0;

   // One untimed pass each, so neither path pays first-touch or a cold
   // OpenBLAS thread pool -- whichever ran first would otherwise absorb it.
   inv_then_multiply(a, b, x, ainv);
   LinearSolveDirect(a, b, x);

   double t0 = now_seconds();
   for (int i = 0; i < iterations; ++i)
   {
      a(0, 0) = base + ((i & 1) ? 1e-6 : 0.0);
      inv_then_multiply(a, b, x, ainv);
      checksum_inv += x(0, 0);
   }
   double t1 = now_seconds();

   for (int i = 0; i < iterations; ++i)
   {
      a(0, 0) = base + ((i & 1) ? 1e-6 : 0.0);
      LinearSolveDirect(a, b, x);
      checksum_solve += x(0, 0);
   }
   double t2 = now_seconds();

   const double us_inv   = (t1 - t0) * 1e6 / iterations;
   const double us_solve = (t2 - t1) * 1e6 / iterations;

   printf("n=%-4d iterations=%-8d inv_us=%9.4f solve_us=%9.4f speedup=%5.2fx\n",
          n, iterations, us_inv, us_solve,
          us_solve == 0.0 ? 0.0 : us_inv / us_solve);
   // Both paths solve the same system, so these agree to roundoff but not
   // bit-for-bit -- different algorithms, and the inverse path is the less
   // accurate one. Printed so a build that silently computes something else is
   // visible rather than merely fast.
   printf("n=%-4d checksum_inv=%.17g checksum_solve=%.17g\n",
          n, checksum_inv, checksum_solve);
}

int main(int argc, char *argv[])
{
   // 3 is ExaConstit's deformation-gradient size and the one the Invert()
   // rewrite is tuned for; the rest show
   // whether the flop-count win grows with n as predicted.
   const int sizes[] = { 3, 4, 8, 15, 16, 32, 64, 128 };
   const double budget = (argc > 1) ? atof(argv[1]) : 2e8;

   for (int s = 0; s < (int)(sizeof(sizes) / sizeof(sizes[0])); ++s)
   {
      const int n = sizes[s];
      const double work_per_op = (double) n * (double) n * (double) n;
      int iterations = (int)(budget / work_per_op);
      if (iterations < 5) { iterations = 5; }
      run(n, iterations);
   }
   return 0;
}
