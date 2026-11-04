// Declarations for the un-rewritable wrappers defined in tessera_wrappers.cpp.
//
// Deliberately free of MFEM headers. An incomplete type is all a reference
// parameter needs, and pulling in densemat.hpp here would drag the annotated
// declaration of Invert() into every file that wants a wrapper -- which is the
// exact thing the wrappers exist to avoid. Safe to include from anywhere.
#ifndef MFEM_TESSERA_WRAPPERS_HPP
#define MFEM_TESSERA_WRAPPERS_HPP

namespace mfem { class DenseMatrix; }

// DenseMatrix::Invert(): LU with partial pivoting, in place, via LAPACK in an
// MFEM_USE_LAPACK build. Carries no tessera_op annotation, so calls to it are
// never lifted and no rewrite rule can match them.
void InvertNoRewrite(mfem::DenseMatrix &a);

// mfem::Mult(b, c, a) and mfem::MultAtB(A, B, AtB), reached the same way and for
// the same reason: the small-matrix replacements below are only valid under a
// size threshold, and above it they must reach the real LAPACK gemm without the
// call being rewritten back onto themselves.
void MultNoRewrite(const mfem::DenseMatrix &b, const mfem::DenseMatrix &c,
                   mfem::DenseMatrix &a);
void MultAtBNoRewrite(const mfem::DenseMatrix &A, const mfem::DenseMatrix &B,
                      mfem::DenseMatrix &AtB);

// NOTE: LinearSolveDirect, in mfem_inv_solve_bench.cpp, deliberately adds no
// wrapper here. Its replacement never needs to form an inverse: an LU solve
// handles every square matrix, and Invert() accepts nothing else
// (densemat.cpp checks Height() == Width()). So it has no fallback path and no
// recursion hazard to escape. Contrast CalcInverseInPlace, whose fast path
// really is capped at n <= 15 and which must therefore reach the real
// Invert() through InvertNoRewrite above.

#endif // MFEM_TESSERA_WRAPPERS_HPP
