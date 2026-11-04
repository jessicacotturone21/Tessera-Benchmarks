// NEGATIVE RESULT -- read this before reusing the file.
//
// This was written to measure the rewrite
//   Transpose(P) -> R ; Mult(R, A) -> RA ; Mult(RA, P)  ->  RAP(P, A, P)
// on the assumption that MFEM's RAP (linalg/sparsemat.hpp:792, "General RAP
// with given R^T, A and P") is a fused sparse triple product.
//
// It is not. RAP(Rt, A, P) in linalg/sparsemat.cpp is:
//
//     SparseMatrix *R = Transpose(Rt);
//     SparseMatrix *RA = Mult(*R, A);
//     delete R;
//     SparseMatrix *RAP_ = Mult(*RA, P);
//     delete RA;
//     return RAP_;
//
// which is character-for-character what bilinearform.cpp:774-787 does inline.
// RAP is a convenience wrapper, not a kernel. So the "rewrite" performs no work
// reduction whatsoever, and both arms below execute the identical algorithm.
//
// Measured anyway, to confirm that: refinements 2-4 x orders 1-3, ratios ranged
// 0.89x to 1.31x with no trend in problem size, and output was bit-identical
// (max|manual - fused| = 0.000e+00). That spread is allocator and cache noise
// around 1.0x, not signal -- and the bit-identical result is not evidence the
// fusion is correct, it is evidence there is no fusion.
//
// WHAT WOULD ACTUALLY BE THE OPTIMIZATION
//
// The inefficiency at those call sites is real: the chain materializes a full
// transposed sparse matrix R and a full intermediate product RA, and sparse
// products are typically denser than either input, so RA can be the largest
// object in the sequence. A genuinely fused row-wise triple product -- the
// shape hypre uses in hypre_ParCSRMatrixRAP -- would avoid both.
//
// But MFEM does not have one, so there is nothing to rewrite onto. That puts
// this outside the model that makes the Invert rule work (retarget a call to a
// better implementation the library already ships) and into "write a new sparse
// kernel first", which is a numerical-kernel contribution rather than a rewrite
// rule.
//
// The harness below is kept because it is still the right measurement rig: it
// builds a realistic P and A from an actual non-conforming assembly rather than
// synthesizing them, so if a fused RAP is ever written, point
// TripleProductRAP at it and this file measures it directly.
//
// WHY THIS SITE
//
// fem/bilinearform.cpp:774-787, BilinearForm::ConformingAssemble(), does:
//
//     SparseMatrix *R  = Transpose(*P);
//     SparseMatrix *RA = mfem::Mult(*R, *mat);
//     delete R;
//     mat = mfem::Mult(*RA, *P);
//     delete RA;
//
// Both intermediates are explicitly deleted, so they are provably dead -- a
// fusion here would be legal. The same shape appears again at
// bilinearform.cpp:1919 with P2, and RAP is called in ~10 other files
// (ex8p.cpp, hdiv_linear_solver.cpp, discrete_divergence.cpp,
// blockstaticcond.cpp, ...). Note what that does and does not mean now that RAP
// is known to be a wrapper: those files are tidier, not faster. Replacing the
// inline chain with a call to RAP is a readability change with no performance
// consequence, which is not worth a rewrite rule.
//
// The operands are global sparse operators whose dimensions are dof counts, so
// there is real work here to eliminate -- just not by calling RAP:
//
//   - Transpose(*P) allocates and builds a complete transposed sparse matrix.
//   - Mult(*R, *mat) allocates and computes a full sparse product -- symbolic
//     phase, numeric phase, index sort -- which is then discarded. Sparse
//     products are typically denser than either input, so RA can be the
//     largest object in the sequence.
//
// WHAT THIS MEASURES
//
// The two routes are timed on the same P and A, taken from a real
// non-conforming assembly rather than synthesized, because the cost is driven
// by sparsity structure and a random sparse matrix would not reproduce it.
//
// The entrywise comparison at the end was written as a correctness check on the
// rewrite. Given what RAP turned out to be, it cannot fail: both arms run the
// same code, so a zero difference confirms nothing. It is retained for the day
// TripleProductRAP points at a genuinely different kernel, when it becomes a
// real check again.
//
// Note this is assembly-time code, not a per-iteration inner loop. It runs on
// every assembly of a non-conforming mesh, so once per refinement in an AMR
// loop. That is a smaller Amdahl share than a Krylov kernel and the honest way
// to quote it is as a share of assembly, not of solve.
//
// Build (plain g++ -- this arm measures whether the rewrite is worth doing at
// all, so it needs no annotation and no reactant-clang; mfem.hpp is therefore
// fine here, unlike in the -fno-exceptions arms of the other benchmarks):
//
// ../build.sh builds it as build/mfem_rap_fusion_gxx.
//
// Usage: mfem_rap_fusion [refinements] [order] [reps]

#include "mfem.hpp"

#include <cstdio>
#include <cstdlib>
#include <sys/time.h>

using namespace mfem;

static double now_seconds()
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// The hand-rolled chain, copied from ConformingAssemble rather than rewritten,
// so the baseline is what MFEM actually executes.
static SparseMatrix *TripleProductManual(const SparseMatrix &P,
                                         const SparseMatrix &A)
{
   SparseMatrix *R  = Transpose(P);
   SparseMatrix *RA = mfem::Mult(*R, A);
   delete R;
   SparseMatrix *out = mfem::Mult(*RA, P);
   delete RA;
   return out;
}

// The fused form. RAP(Rt, A, P) with Rt = P is P^T A P.
static SparseMatrix *TripleProductRAP(const SparseMatrix &P,
                                      const SparseMatrix &A)
{
   return RAP(P, A, P);
}

int main(int argc, char *argv[])
{
   const int refinements = (argc > 1) ? atoi(argv[1]) : 3;
   const int order       = (argc > 2) ? atoi(argv[2]) : 2;
   const int reps        = (argc > 3) ? atoi(argv[3]) : 3;

   // A non-conforming mesh is the whole point: GetConformingProlongation()
   // returns nullptr on a conforming mesh and ConformingAssemble() early-exits,
   // so there would be nothing to measure.
   Mesh mesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
   mesh.EnsureNCMesh();
   for (int i = 0; i < refinements; ++i)
   {
      mesh.RandomRefinement(0.4);
   }

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);

   BilinearForm a(&fes);
   a.AddDomainIntegrator(new DiffusionIntegrator);
   a.Assemble();
   a.SpMat().Finalize();

   const SparseMatrix *P = fes.GetConformingProlongation();
   if (!P)
   {
      printf("mesh is conforming -- no prolongation, nothing to measure\n");
      return 1;
   }
   const SparseMatrix &A = a.SpMat();

   printf("elements=%d vdofs=%d tdofs=%d order=%d\n",
          mesh.GetNE(), fes.GetVSize(), fes.GetTrueVSize(), order);
   printf("A: %d x %d  nnz=%d\n", A.Height(), A.Width(), A.NumNonZeroElems());
   printf("P: %d x %d  nnz=%d\n\n", P->Height(), P->Width(),
          P->NumNonZeroElems());

   // One untimed pass each so neither route pays first-touch or allocator
   // warmup.
   { SparseMatrix *w = TripleProductManual(*P, A); delete w; }
   { SparseMatrix *w = TripleProductRAP(*P, A);    delete w; }

   double t0 = now_seconds();
   SparseMatrix *man = NULL;
   for (int r = 0; r < reps; ++r)
   {
      delete man;
      man = TripleProductManual(*P, A);
   }
   double t1 = now_seconds();

   double t2 = now_seconds();
   SparseMatrix *fused = NULL;
   for (int r = 0; r < reps; ++r)
   {
      delete fused;
      fused = TripleProductRAP(*P, A);
   }
   double t3 = now_seconds();

   const double t_man   = (t1 - t0) / reps;
   const double t_fused = (t3 - t2) / reps;

   printf("manual Transpose+Mult+Mult : %.4f s   nnz=%d\n",
          t_man, man->NumNonZeroElems());
   printf("fused RAP                  : %.4f s   nnz=%d\n",
          t_fused, fused->NumNonZeroElems());
   printf("speedup                    : %.2fx\n", t_man / t_fused);

   // The fusion must be exact. Anything above roundoff means the rewrite is
   // wrong, not that it trades accuracy for speed.
   SparseMatrix *diff = Add(1.0, *man, -1.0, *fused);
   printf("max|manual - fused|        : %.3e\n", diff->MaxNorm());
   delete diff;

   delete fused;
   delete man;
   return 0;
}
