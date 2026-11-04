// MFEM tessera optimization rules and their replacement implementations.
//
// Counterpart to mpfr/tessera_optimizations.h. That header ships rules only,
// because every right-hand side there is a real MPFR function. The rules here
// rewrite onto helpers that do not exist in MFEM, so this header has to supply
// the implementations as well -- a kernel that wants the optimization includes
// this file and gets both. Nothing to link.
//
// Include this INSTEAD of writing a local helper. Defining the replacement in
// the benchmark itself works, but it puts the recursion hazard documented under
// CalcInverseInPlace into every kernel that wants the rewrite.
//
// Build: -DTESSERA_ENABLE_ANNOTATIONS enables everything here. The rules
// additionally need -DMFEM_ENABLE_TESSERA_ANNOTATIONS, which is what attaches
// tessera_op to the MFEM functions on the left-hand sides. Consumers must also
// compile and link tessera_wrappers.cpp.
//
// ---------------------------------------------------------------------------
// WHAT IS AND IS NOT GUARANTEED
// ---------------------------------------------------------------------------
//
// The rewrite is unconditional; the fast path is not. Every Invert() call site
// becomes CalcInverseInPlace at compile time, always. What is chosen at
// runtime is the implementation: the closed-form inverse for square n <= 3,
// LU for everything else. The replacement is therefore total -- any matrix
// Invert() accepts, CalcInverseInPlace also handles. Verified for n = 1..8
// against A*inv(A) = I in the annotated build; see fallback_test.cpp.
//
// The speedup is not total, but the fallback is not a penalty either. The win
// comes from avoiding Invert()'s two heap allocations, which only the n <= 3
// path does. Measured, one inverse per iteration, ns each:
//
//     n:        2       3       4       5       6       8      12
//     base: 373.9   425.5   514.6   570.9   665.0   839.6  1504.0
//     annot: 44.4    64.3   490.5   580.4   632.6   876.8  1488.2
//     ratio: 8.4x    6.6x   1.05x   0.98x   1.05x   0.96x   1.01x
//
// Those n >= 4 columns are SUPERSEDED. They measured the state before the
// stack-LUFactors tier existed, when every n >= 4 fell straight through to
// InvertNoRewrite; the 0.96x-1.05x spread is the guard branch and a
// non-inlinable call disappearing into the noise of the LU. With the middle
// tier in place, from mfem_invert_tiers.cpp (ns per inverse, g++ -O2):
//
//     n:        4       5       6       8      10      12      15
//     Invert: 403.1  470.9   559.4   780.1  1122.0  1450.4  2072.6
//     tier:   352.0  409.0   472.4   669.6   957.6  1254.9  1812.2
//     ratio:  1.15x  1.15x   1.18x   1.17x   1.17x   1.16x   1.14x
//
// So the band is worth a flat ~1.16x rather than nothing. Flat, notably -- the
// win neither grows nor decays across 4..15, because the fixed overhead being
// removed shrinks in relative terms exactly as fast as MFEM's hand-written
// GetInverseMatrix loses ground to LAPACK's blocked getri.
//
// And the 15 boundary is now measured, not merely inherited from deal.II. The
// crossover sits at n = 16..20:
//
//     n:       16     20     24     32     48     64
//     ratio: 1.09x  1.04x  0.95x  0.91x  0.85x  0.83x
//
// Above ~20 the stack tier would be a pessimization, so the InvertNoRewrite
// fallback above 15 is correct and deal.II's threshold lands in the right place.
// (mfem_invert_tiers.cpp also reports n = 96 and 128 at 1.55x-1.63x, but the
// absolute Invert times jump 7x between n=64 and n=96, which looks like an
// OpenBLAS threading artifact rather than signal. Do not read those two rows as
// a second crossover without investigating them.)
//
// THE NUMBERS TO QUOTE are neither of the tables above. Both are g++ arms
// comparing hand-written helpers, which measures whether the optimization is
// worth doing, not what the rewrite delivers. For that, mfem_invert_tiers_rewrite.cpp
// calls a.Invert() and nothing else, so annotations alone decide whether it
// becomes CalcInverseInPlace, with the compiler held fixed. rcbase/annotated
// ratio, -march=native, median of three paired rounds:
//
//     n:        3      4      6      8     10     12     15  |    16     20
//     ratio: 3.50x  1.01x  1.87x  1.63x  1.50x  1.44x  1.30x | 1.00x  0.98x
//                          \____________ stack LU ________/  | \_ fallback _/
//
// So through the rewrite the middle tier is worth 1.30x-1.87x, better than the
// g++ probe's flat 1.16x suggested, and it decays with n rather than staying
// flat. The n = 16 and 20 columns are controls: they take InvertNoRewrite, and
// landing on 1.00x confirms the guard branch and the non-inlinable fallback call
// cost nothing measurable. So no size loses and the rewrite stays safe to enable
// indiscriminately.
//
// TWO OPEN QUESTIONS, both stable across rounds rather than noise:
//
//   n = 4 gets no win at all (1.01x) while n = 6 gets 1.87x. Consistent in six
//   runs across both -march settings. Unexplained -- it is the bottom of the
//   tier's range, so worth understanding before quoting the range as uniform.
//
//   n = 3 measured 7.5x before -march=native and 3.50x after. The absolute
//   annotated time barely moved, so something in the rcbase path got faster.
//   Not investigated. Note the defgrad kernel's end-to-end figure is ~3.04x and
//   did not move with -march, so this does not affect the headline result.
//
// -march=native matters here and is now in the build script's COMMON_FLAGS for
// all arms: reactant-clang does not vectorize small dense loops at its default
// -target-cpu x86-64. See the comment there for the measurements.
//
// Behaviour on singular input DOES change, and this is the one to watch when
// reusing this header. Invert() calls mfem_error and aborts. This does not:
// for n <= 3, CalcInverse's determinant check is MFEM_DEBUG-only, so a release
// build divides by a zero determinant and propagates NaN; for n > 3 the LU
// fallback inherits Invert()'s behaviour unchanged. A kernel that can drive a
// matrix to singular -- a Newton iteration wandering into a degenerate
// deformation gradient, say -- trades a loud abort for quiet NaN.
#ifndef MFEM_TESSERA_OPTIMIZATIONS_HPP
#define MFEM_TESSERA_OPTIMIZATIONS_HPP

// Only densemat.hpp, not the umbrella mfem.hpp -- see the note in
// mfem_defgrad_kernel.cpp. The latter cannot be compiled with -fno-exceptions.
#include "linalg/densemat.hpp"

// For std::abs and std::isfinite in the singular-matrix guard below.
#include <cmath>

// Upper bound of the stack-LUFactors tier in CalcInverseInPlace, and the size of
// the stack buffers it declares. These MUST agree: the guard is
// `a.Height() <= TESSERA_INVERT_STACK_MAX` and the buffer is
// TESSERA_INVERT_STACK_MAX^2 reals, so raising one without the other is a stack
// overflow rather than a wrong answer.
//
// 15 is deal.II's threshold (FullMatrix::gauss_jordan gates its getrf+getri path
// on n_cols() > 15), which also keeps the buffer at 15*15*8 = 1800 bytes.
#define TESSERA_INVERT_STACK_MAX 15

// Fallback wrappers. tessera_wrappers.cpp MUST be compiled and linked by any
// consumer of this header -- omitting it is an undefined-symbol error at link
// time, not a silent miscompile.
#include "tessera_wrappers.hpp"

// ---------------------------------------------------------------------------
// mfem.invert(x) -> mfem.calc_inverse_inplace(x)
// ---------------------------------------------------------------------------

// Allocation-free in-place inverse for square n <= 3.
//
// The stack buffer is the point: Invert()'s cost is dominated by its two heap
// allocations, so a helper that allocated its own temporary would hand most of
// the win straight back. DenseMatrix(real_t*, int, int) wraps external storage
// without taking ownership.
//
// The guard is required, not defensive. CalcInverse asserts
// Width() <= Height() && Width() >= 1 && Height() <= 3, and in a release build
// those asserts are gone: its switch on Height() has no default case, so a 4x4
// leaves the output untouched, and the Width() < Height() branch computes a
// left inverse whose shape (Width x Height) does not match what an in-place
// inverse can write back. Hence square-only, not merely CalcInverse's own
// precondition.
#ifdef TESSERA_ENABLE_ANNOTATIONS
__attribute__((tessera_op("mfem.calc_inverse_inplace(a:byref:result)")))
#endif
inline void CalcInverseInPlace(mfem::DenseMatrix &a)
{
   if (a.Height() == a.Width() && a.Height() >= 1 && a.Height() <= 3)
   {
      // Unconditional, not MFEM_DEBUG-only, and that is the point.
      //
      // CalcInverse has its own singular-matrix check, but it sits inside
      // #ifdef MFEM_DEBUG (densemat.cpp, just above the switch on Height()).
      // In the release build this rewrite is measured in, a singular matrix
      // therefore divides by a zero determinant and returns NaN, where
      // Invert() would have called mfem_error and aborted -- LAPACK's dgetrf
      // reports a zero pivot and Invert() turns that into "Error in DGETRF".
      //
      // Trading an abort for a quiet NaN is the one place this rewrite is not
      // behaviour-preserving, and it is worse than it sounds in a plasticity
      // code: a singular deformation gradient means the Newton iteration has
      // already reached something unphysical. An abort says where. A NaN
      // propagates into the stress update and resurfaces much later as a
      // convergence failure with no obvious origin.
      //
      // The test is |det| > 0, which is false for +-0 and for NaN, and it
      // matches what Invert() actually detects: dgetrf fails on an exactly
      // zero pivot, so a merely ill-conditioned matrix passes both paths.
      // This deliberately does NOT reproduce CalcInverse's debug assert, whose
      // scale-relative threshold needs FNorm() and pow() -- a sqrt and a
      // libm call, which would cost more than the inverse it guards.
      //
      // Cost is ~12 flops: Det() for n <= 3 is closed-form, and duplicates a
      // determinant kernels::CalcInverse computes again internally. Measured
      // on mfem_kernel_headroom's INVERT_ONLY arm, guarded against unguarded,
      // interleaved over 5 paired rounds: 0.3092 s vs 0.3012 s, so ~2.6% --
      // small but outside the noise, and the guarded arm was slower in every
      // pair. It moves the end-to-end headline from ~3.07x to ~3.05x.
      const mfem::real_t det = a.Det();
      if (!(std::abs(det) > 0.0) || !std::isfinite(det))
      {
         mfem::mfem_error("CalcInverseInPlace(): singular matrix");
      }

      mfem::real_t buf[9];
      mfem::DenseMatrix tmp(buf, a.Height(), a.Width());
      mfem::CalcInverse(a, tmp);

      const int n = a.Height() * a.Width();
      mfem::real_t *d = a.Data();
      for (int i = 0; i < n; ++i) { d[i] = buf[i]; }
   }
   else if (a.Height() == a.Width() && a.Height() <= TESSERA_INVERT_STACK_MAX)
   {
      // Middle tier: 4 <= n <= 15. CalcInverse cannot reach here (it asserts
      // Height() <= 3 and its switch has no default), so before this tier
      // existed every n >= 4 fell through to InvertNoRewrite and the rewrite
      // measured 1.00x -- see the table at the top of this file, where n = 4..12
      // sit at 0.96x-1.05x. That band is the whole point of this branch.
      //
      // What it eliminates relative to Invert(): both heap allocations (ipiv and
      // the getri workspace) and the getri workspace-size query, which is a
      // third LAPACK call that computes only an integer. LUFactors takes
      // caller-provided storage, so nothing here allocates.
      //
      // GetInverseMatrix is deliberately the routine used, not getri: it carries
      // no MFEM_USE_LAPACK gate at all (densemat.cpp -- the gates in LUFactors
      // are on Factor, Solve and RightSolve only), so it is a hand-written
      // triangular inversion in every build. Factor still reaches getrf under
      // LAPACK; eliminating that too would mean copying MFEM's own non-LAPACK
      // Factor branch, which is the follow-up if measurement says the remaining
      // getrf dispatch still dominates at the bottom of this range.
      //
      // The singular check is free here, unlike the Det() guard above: Factor
      // returns info == 0 from getrf, which is exactly the condition Invert()
      // turns into mfem_error("Error in DGETRF"). Same abort, no added flops.
      //
      // The bound is deal.II's, not invented: FullMatrix::gauss_jordan() gates
      // its getrf+getri path on n_cols() > 15 with the comment "it is usually
      // not efficient to use Lapack for very small matrices". 15*15*8 = 1800
      // bytes is also about as much as belongs on a stack, which is plausibly
      // how they arrived at it. Treat it as a measured boundary rather than an
      // inherited one -- see mfem_invert_tiers.cpp.
      const int n = a.Height();
      mfem::real_t buf[TESSERA_INVERT_STACK_MAX * TESSERA_INVERT_STACK_MAX];
      int          ipiv[TESSERA_INVERT_STACK_MAX];

      const mfem::real_t *src = a.Data();
      for (int i = 0; i < n * n; ++i) { buf[i] = src[i]; }

      mfem::LUFactors lu(buf, ipiv);
      if (!lu.Factor(n))
      {
         mfem::mfem_error("CalcInverseInPlace(): singular matrix");
      }
      // Factors live in buf, so writing the inverse straight back into a is
      // safe and gives Invert()'s in-place semantics with no second copy.
      lu.GetInverseMatrix(n, a.Data());
   }
   else
   {
      // Not a.Invert(). Read this before simplifying it.
      //
      // a.Invert() is exactly the pattern the rule below rewrites, and the
      // rewrite is applied greedily across the whole module without excluding
      // the body of the op it rewrites onto. Written directly, this call
      // becomes a call to CalcInverseInPlace itself, and every matrix that
      // fails the guard above recurses until the stack dies -- precisely the
      // inputs the guard exists to protect. That is not hypothetical: it is
      // what this function did before this comment existed, and `grep -c
      // Invert` on the annotated IR returned 0.
      //
      // Two shortcuts do not work. A wrapper in this same header changes
      // nothing, because the match keys on the callee symbol wherever the call
      // sits. Forcing an indirect call, so there is no callee symbol to match,
      // fails earlier and louder: FuncOpRewrite converts an annotated
      // llvm.func into a tessera.define, and llvm.mlir.addressof cannot
      // reference one, so merely naming &DenseMatrix::Invert fails the
      // pipeline verifier.
      //
      // What works is calling Invert() from a TU where it is not annotated.
      // See tessera_wrappers.cpp -- and note this is real Invert(), so the
      // fallback keeps LAPACK semantics exactly.
      //
      // Replace this with a plain a.Invert() in a function marked
      //     __attribute__((noinline, tessera_no_lift))
      // if that attribute ever exists. noinline would not be optional there:
      // the raising pipeline runs `inline` as its first pass, well before
      // lift-tessera-annotations, so an inlinable wrapper loses its scope
      // before anything can honour it.
      InvertNoRewrite(a);
   }
}

// ---------------------------------------------------------------------------
// mfem.mult(b, c, a)       -> mfem.mult_small(b, c, a)
// mfem.mult_at_b(A, B, C)  -> mfem.mult_at_b_small(A, B, C)
// ---------------------------------------------------------------------------
//
// Same defect as Invert(), different entry points. Nine gemm functions in
// densemat.cpp dispatch to dgemm under MFEM_USE_LAPACK with no size check;
// deal.II's four equivalents (FullMatrix::mmult, Tmmult, mTmult, TmTmult) gate
// theirs on n*m*k > 300 with the comment "it is usually not efficient to use
// BLAS for very small matrices". Only the two entry points ExaConstit's
// deformation-gradient loop actually calls are rewritten here.
//
// THE KERNELS BELOW ARE COPIES, ON PURPOSE
//
// MFEM already ships these as mfem::kernels::Mult and kernels::AddMultAtB, and
// its own non-LAPACK #else branches call them. They cannot be reached from here:
// linalg/kernels.hpp includes tlayout.hpp -> fespace.hpp -> mesh.hpp ->
// general/zstr.hpp, which uses throw and will not compile under the
// -fno-exceptions that reactant-clang requires. So they are copied verbatim
// rather than reimplemented -- what this rewrite claims to deliver is what MFEM
// itself runs without LAPACK, and a hand-tuned variant would measure something
// MFEM would never execute.
namespace tessera_kernels
{

// Verbatim from linalg/kernels.hpp, mfem::kernels::AddMult.
inline void AddMult(const int Aheight, const int Awidth, const int Bwidth,
                    const mfem::real_t *Bdata, const mfem::real_t *Cdata,
                    mfem::real_t *Adata, const mfem::real_t alpha,
                    const mfem::real_t beta)
{
   const int ah_x_aw = Aheight * Awidth;
   if (beta == 0.0)
   {
      for (int i = 0; i < ah_x_aw; i++) { Adata[i] = 0.0; }
   }
   else if (beta != 1.0)
   {
      for (int i = 0; i < ah_x_aw; i++) { Adata[i] *= beta; }
   }
   for (int j = 0; j < Awidth; j++)
   {
      for (int k = 0; k < Bwidth; k++)
      {
         const mfem::real_t val = alpha * Cdata[k + j * Bwidth];
         for (int i = 0; i < Aheight; i++)
         {
            Adata[i + j * Aheight] += val * Bdata[i + k * Aheight];
         }
      }
   }
}

inline void Mult(const int Aheight, const int Awidth, const int Bwidth,
                 const mfem::real_t *Bdata, const mfem::real_t *Cdata,
                 mfem::real_t *Adata)
{
   AddMult(Aheight, Awidth, Bwidth, Bdata, Cdata, Adata, 1.0, 0.0);
}

// Verbatim from linalg/kernels.hpp, the three-argument mfem::kernels::AddMultAtB.
// Note it ACCUMULATES -- see MultAtB below, which must zero first.
inline void AddMultAtB(const int Aheight, const int Awidth, const int Bwidth,
                       const mfem::real_t *Adata, const mfem::real_t *Bdata,
                       mfem::real_t *AtBdata)
{
   mfem::real_t *c = AtBdata;
   for (int i = 0; i < Bwidth; ++i)
   {
      for (int j = 0; j < Awidth; ++j)
      {
         mfem::real_t val = 0.0;
         for (int k = 0; k < Aheight; ++k)
         {
            val += Adata[j * Aheight + k] * Bdata[i * Aheight + k];
         }
         *c += val;
         c++;
      }
   }
}

inline void MultAtB(const int Aheight, const int Awidth, const int Bwidth,
                    const mfem::real_t *Adata, const mfem::real_t *Bdata,
                    mfem::real_t *AtBdata)
{
   // kernels::MultAtB reaches its work through the alpha/beta overload with
   // beta = 0, which zeroes the output first. The three-argument AddMultAtB
   // above does not, so zero here. Omitting this does not fail loudly: the
   // result accumulates across calls and only shows up as a drifting answer.
   const int aw_x_bw = Awidth * Bwidth;
   for (int i = 0; i < aw_x_bw; i++) { AtBdata[i] = 0.0; }
   AddMultAtB(Aheight, Awidth, Bwidth, Adata, Bdata, AtBdata);
}

// deal.II's threshold, applied to the same product it uses: for mmult the
// condition is this->n() * this->m() * src.n() > 300, i.e. contraction length
// times output extent. Below it, the native loop; at or above, real gemm.
inline bool small_enough(int Aheight, int Awidth, int Bwidth)
{
   return (Aheight * Awidth * Bwidth) <= 300;
}

} // namespace tessera_kernels

// a = b * c.  Falls back to the real Mult above the threshold, through the
// un-annotated wrapper for the same recursion reason documented under
// CalcInverseInPlace.
//
// b and c are :byref ONLY BECAUSE mfem::Mult's annotation in densemat.hpp marks
// them that way. A rule copies the matched operands straight onto the
// replacement, so the two signatures have to agree operand for operand; if this
// one says plain pointer while mfem.mult says byref, the rewrite builds a
// tessera.call handing a DenseMatrix value to a ptr parameter and the module
// fails to verify:
//
//   'tessera.call' op operand type mismatch: expected operand type '!llvm.ptr',
//   but provided '!llvm.struct<"class.mfem::DenseMatrix.1", ...>'
//
// which aborts the whole header, not just the rule. If densemat.hpp:564 ever
// goes back to `mfem.mult(b, c, a:byref:result)`, drop the two :byref marks
// here in the same commit.
#ifdef TESSERA_ENABLE_ANNOTATIONS
__attribute__((tessera_op("mfem.mult_small(b:byref, c:byref, a:byref:result)")))
#endif
inline void MultSmall(const mfem::DenseMatrix &b, const mfem::DenseMatrix &c,
                      mfem::DenseMatrix &a)
{
   const int ah = a.Height(), aw = a.Width(), bw = b.Width();
   if (tessera_kernels::small_enough(ah, aw, bw))
   {
      tessera_kernels::Mult(ah, aw, bw, b.Data(), c.Data(), a.Data());
   }
   else
   {
      MultNoRewrite(b, c, a);
   }
}

// AtB = A^t * B.  A and B are :byref to track mfem::MultAtB in densemat.hpp --
// see the note on MultSmall above for why the two signatures must agree.
#ifdef TESSERA_ENABLE_ANNOTATIONS
__attribute__((tessera_op("mfem.mult_at_b_small(A:byref, B:byref, AtB:byref:result)")))
#endif
inline void MultAtBSmall(const mfem::DenseMatrix &A, const mfem::DenseMatrix &B,
                         mfem::DenseMatrix &AtB)
{
   const int ah = A.Height(), aw = A.Width(), bw = B.Width();
   if (tessera_kernels::small_enough(ah, aw, bw))
   {
      tessera_kernels::MultAtB(ah, aw, bw, A.Data(), B.Data(), AtB.Data());
   }
   else
   {
      MultAtBNoRewrite(A, B, AtB);
   }
}

#ifdef TESSERA_ENABLE_ANNOTATIONS

// Forces CalcInverseInPlace to be emitted in every TU that includes this
// header. Without it, a TU that includes the header and calls Invert() but
// never names CalcInverseInPlace does not emit the helper at all -- it is
// inline, hence linkonce_odr -- so the rewrite has no tessera.define to
// retarget onto and silently does not fire. The result is a correct,
// unoptimized binary with no diagnostic. That is how this was found: a
// microbenchmark measured 1.00x and its object had no CalcInverseInPlace
// symbol and an unrewritten `U mfem::DenseMatrix::Invert()`.
//
// It has to be a CALL, not __attribute__((used)) on the helper itself. `used`
// emits an llvm.compiler.used entry, which is an addressof -- and an annotated
// function's llvm.func has already become a tessera.define, which
// llvm.mlir.addressof cannot reference. That fails the pipeline verifier, the
// same way naming &DenseMatrix::Invert does.
//
// This function is never called. `used` is safe on IT because it carries no
// annotation and stays an ordinary llvm.func.
namespace tessera_detail
{
__attribute__((used, noinline))
static void keepalive_calc_inverse_inplace()
{
   mfem::real_t buf[9] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
   mfem::DenseMatrix m(buf, 3, 3);
   CalcInverseInPlace(m);
}

// Same requirement for the two gemm replacements, and the same failure mode if
// omitted: the rule finds no tessera.define to retarget onto and silently does
// not fire, leaving a correct but unoptimized binary with no diagnostic.
__attribute__((used, noinline))
static void keepalive_mult_small()
{
   mfem::real_t bb[9] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
   mfem::real_t cc[9] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
   mfem::real_t aa[9] = { 0.0 };
   mfem::DenseMatrix b(bb, 3, 3), c(cc, 3, 3), a(aa, 3, 3);
   MultSmall(b, c, a);
   MultAtBSmall(b, c, a);
}
}

#pragma optimize "mfem.invert(x) -> mfem.calc_inverse_inplace(x)"
#pragma optimize "mfem.mult(b, c, a) -> mfem.mult_small(b, c, a)"
#pragma optimize "mfem.mult_at_b(A, B, C) -> mfem.mult_at_b_small(A, B, C)"
#endif

// NOT HERE, ON PURPOSE: mfem.mult(mfem.invert(a), b, x) -> mfem.linear_solve(...)
//
// The inv-then-multiply -> solve rewrite and its replacement op live in
// mfem_inv_solve_bench.cpp instead, following the convention the MPFR shift
// benchmarks use for a rule that has not settled yet. Two reasons, and the
// second is the load-bearing one:
//
//   1. Every consumer of this header would inherit an unproven rule.
//
//   2. It would COMPETE with the mfem.mult rule above. Both match the same
//      mfem::Mult call; the inv->solve rule needs to match the whole chain,
//      but if mult -> mult_small fires first the chain is gone and inv->solve
//      can never match. That interaction has not been characterised, and the
//      defgrad kernel -- the headline result -- depends on the mfem.mult rule
//      firing exactly as it does today. Adding a competitor here risks that
//      number for a rule that is still being brought up.
//
// Move it here once the interaction is understood and settled.

#endif // MFEM_TESSERA_OPTIMIZATIONS_HPP
