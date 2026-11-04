// Benchmark for the optimization:
//   mfem.dense_matrix_inverse(M)  ->  mfem.dense_matrix_inverse(M, spd=true)
// applicable when M is provably symmetric positive definite.
//
// WHY THIS SITE
//
// MFEM's DenseMatrixInverse selects its factorization from a constructor flag
// (linalg/densemat.cpp, DenseMatrixInverse::Init):
//
//     if (spd) factors = new CholeskyFactors();
//     else     factors = new LUFactors();
//     ...
//     if (!spd) ipiv = new int[m];        // LU also needs a pivot array
//
// and `spd` defaults to false in all three constructors. Two MFEM sites factor
// a provably SPD mass matrix without setting it:
//
//   fem/transfer.cpp:564   Minv_lor_el(&M_lor_el)   M_lor_el from MassIntegrator (562)
//   fem/fe/fe_pos.cpp:74   pos_mass_inv(pos_mass)   pos_mass from MassIntegrator (69)
//
// NOT a third site, despite appearances: fem/dgmassinv.cpp:57 also calls
// LUFactors on something, but that something is d2q->B, the DofToQuad
// basis-change matrix between two L2 bases -- an interpolation operator, not a
// mass matrix. A general basis change is not symmetric, so Cholesky there would
// be incorrect, not merely slower. The filename is misleading; read the operand.
//
// CholeskyFactors appears in exactly two non-test sites in all of MFEM
// (fem/lininteg.cpp:1093, 1099), so the fast path exists and is essentially
// unused.
//
// The two valid sites fall in DIFFERENT regimes, and it matters -- see MEASURED
// RESULT below:
//
//   fe_pos.cpp:74    pos_mass_inv.Mult(mixed_mass, I)   -> factors->Solve()
//                    A SOLVE, not an inverse. DenseMatrixInverse::Mult is
//                    { X = B; factors->Solve(...); } -- nothing is ever
//                    materialized. This is the clean case: ~2x on the
//                    factorization at every size tested, no threshold needed.
//                    Size is dof = Pow(p+1, dims), so 8/27/64/125 in 3D.
//
//   transfer.cpp:583 Minv_lor_el.GetInverseMatrix(M_lor_el)
//                    Materializes. Size-sensitive: wins below n ~= 27, loses
//                    above. ndof_lor = fe_lor.GetDof() is a runtime property of
//                    the LOR space, so which side it lands on cannot be
//                    determined statically.
//
// Unrelated but noted while reading fe_pos.cpp: line 63 in the sibling branch
// does a bare I.Invert(), which is the LAPACK-gated DenseMatrix::Invert() -- one
// more call site for the size-threshold finding, in MFEM's own code.
//
// Cholesky is ~n^3/3 against LU's ~2n^3/3, so the expected win is asymptotic --
// a factor on the factorization itself, not a fixed overhead. That matters
// because the previous candidate in this family (eliminating LAPACK's workspace
// query) turned out to be a fixed cost that vanished into measurement noise.
//
// MEASURED RESULT -- the answer is size-dependent, so read this before applying
// the rewrite anywhere.
//
//   order    n   factor only        factor + materialize inverse
//       1    8      1.32x                   1.58x
//       2   27      2.26x                   3.18x
//       3   64      2.00x                   0.53x    <-- pessimization
//       4  125      2.08x                   0.59x    <-- pessimization
//       5  216      1.27x                   0.88x    <-- pessimization
//
// FACTORIZATION ALONE behaves exactly as the flop counts predict: a consistent
// ~2x for Cholesky over n = 27..125. So for any consumer that factors and then
// SOLVES, the rewrite is unambiguously correct and worth ~2x, at every size
// tested.
//
// FACTOR-THEN-MATERIALIZE-THE-INVERSE inverts sign at n >= 64, and the cause is
// an asymmetry in MFEM rather than anything about Cholesky:
//
//   CholeskyFactors::GetInverseMatrix (densemat.cpp:3923) does an O(n^2)
//     triangular copy, then calls potri_, then symmetrizes.
//   LUFactors::GetInverseMatrix has NO LAPACK path at all -- it is a tight
//     hand-written triangular inversion with no copies.
//
// So the full-inverse comparison is not Cholesky vs LU; it is two differently
// engineered routines, and at larger n the extra data movement plus a potri_
// dispatch loses to the hand-written loop. Two consequences:
//
//   1. The rewrite needs a size threshold when the consumer materializes an
//      inverse -- the same shape of fix that deal.II applies to its own
//      LAPACK gates, and that MFEM's Invert() lacks.
//   2. MFEM's CholeskyFactors::GetInverseMatrix underperforming
//      LUFactors::GetInverseMatrix is backwards on flop counts and looks like
//      an implementation issue worth reporting upstream independently. If it
//      were engineered like the LU path, the rewrite would presumably win at
//      all sizes.
//
// The correctness column (max|LU inverse - Cholesky inverse|) runs 2.8e-14 at
// n=8 to 2.8e-10 at n=216. These are different algorithms, so agreement is at
// roundoff rather than bit-identical, and the growth tracks the conditioning of
// high-order mass matrices. Nothing there indicates a wrong result.
//
// WHY IT FITS A CALL-LEVEL REWRITE
//
// The SPD property comes from the identity of the producing call, not from any
// structural analysis of the matrix:
//
//   mass_integ.AssembleElementMatrix(..., M) ; DenseMatrixInverse(M)
//     -> mass_integ.AssembleElementMatrix(..., M) ; DenseMatrixInverse(M, true)
//
// No loop reasoning, no sparsity derivation, no block-structure inference. Just
// a dataflow edge from a producer whose output is known SPD by domain
// knowledge. Nothing in the LLVM IR of a mass matrix says "positive definite",
// so this is knowledge a general compiler cannot derive.
//
// PRECONDITION THAT MATTERS
//
// A MassIntegrator built with a sign-changing coefficient is NOT SPD, and
// Cholesky would fail on it. The rewrite is only valid when the coefficient is
// absent or provably non-negative. This benchmark uses the no-coefficient form,
// which is unconditionally SPD.
//
// Sizes are real element mass matrices, n = (order+1)^3 for 3D hexes, which is
// what the three call sites above actually see.
//
// ../build.sh builds it as build/mfem_spd_factor_gxx.

#include "mfem.hpp"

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

int main(int argc, char *argv[])
{
   const int reps = (argc > 1) ? atoi(argv[1]) : 2000;

   printf("%5s %6s  %12s %12s %9s   %12s %12s %9s   %s\n",
          "order", "n", "LU factor", "Chol factor", "ratio",
          "LU inverse", "Chol inverse", "ratio", "max|diff|");

   for (int order = 1; order <= 5; ++order)
   {
      // A real element mass matrix: unconditionally SPD, and exactly the sizes
      // the three call sites see.
      Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
      H1_FECollection fec(order, 3);
      FiniteElementSpace fes(&mesh, &fec);
      const FiniteElement *fe = fes.GetFE(0);
      ElementTransformation *tr = mesh.GetElementTransformation(0);

      MassIntegrator mi;
      DenseMatrix M;
      mi.AssembleElementMatrix(*fe, *tr, M);
      const int n = M.Height();

      // --- factorization only ---
      double t0 = now_seconds();
      for (int r = 0; r < reps; ++r)
      {
         DenseMatrix A(M);
         Array<int> ipiv(n);
         LUFactors lu(A.Data(), ipiv.GetData());
         lu.Factor(n);
      }
      double t1 = now_seconds();

      double t2 = now_seconds();
      for (int r = 0; r < reps; ++r)
      {
         DenseMatrix A(M);
         CholeskyFactors chol(A.Data());
         chol.Factor(n);
      }
      double t3 = now_seconds();

      // --- the actual user-visible rewrite: construct + materialize inverse,
      //     which is what transfer.cpp and fe_pos.cpp do ---
      DenseMatrix inv_lu(n), inv_ch(n);

      double t4 = now_seconds();
      for (int r = 0; r < reps; ++r)
      {
         DenseMatrixInverse dmi(M, false);       // LU  -- the current default
         dmi.GetInverseMatrix(inv_lu);
      }
      double t5 = now_seconds();

      double t6 = now_seconds();
      for (int r = 0; r < reps; ++r)
      {
         DenseMatrixInverse dmi(M, true);        // Cholesky -- the rewrite
         dmi.GetInverseMatrix(inv_ch);
      }
      double t7 = now_seconds();

      // Different algorithms, so expect roundoff-level agreement rather than
      // bit-identity. Anything large means the SPD assumption was wrong.
      DenseMatrix d(inv_lu);
      d -= inv_ch;
      const double maxdiff = d.MaxMaxNorm();

      const double f_lu = t1 - t0, f_ch = t3 - t2;
      const double i_lu = t5 - t4, i_ch = t7 - t6;

      printf("%5d %6d  %12.4f %12.4f %8.2fx   %12.4f %12.4f %8.2fx   %.2e\n",
             order, n, f_lu, f_ch, f_lu / f_ch, i_lu, i_ch, i_lu / i_ch,
             maxdiff);
   }

   return 0;
}
