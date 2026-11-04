// MFEM tessera optimization rules.
//
// Rules only. Every right-hand side and every condition query is one of MFEM's
// own functions, annotated where MFEM declares it (linalg/densemat.hpp,
// linalg/kernels.hpp, gated on MFEM_ENABLE_TESSERA_ANNOTATIONS). Nothing here
// is a helper, a replacement implementation or a wrapper; the previous
// version, which shipped InvertSmall/InvertStackLU/MultSmall/MultAtBSmall and
// two size-query accessors, is in pre_real_functions/.
//
// Build: -DTESSERA_ENABLE_ANNOTATIONS -DMFEM_ENABLE_TESSERA_ANNOTATIONS, and
// -include this file (how the ExaConstit benchmark gets it without touching
// ExaConstit's source). Nothing to link.
//
// Works against both MFEM trees in use: the main checkout
// (/mnt2/jessicacotturone21/mfem, MFEM_USE_LAPACK=YES) and ExaConstit's fork
// (exaconstit/exaconstit_builds/mfem, MFEM_USE_LAPACK=NO), which carry the same
// annotations (except operator=, which is `= default` in the main checkout and
// left unannotated there).
//
// ---------------------------------------------------------------------------
// CONDITIONS
// ---------------------------------------------------------------------------
//
// Each rule's condition is checked at compile time when the IR settles it and
// otherwise becomes a run-time guard: the then-branch is the replacement, the
// else-branch is the original call, marked so that rule does not rewrite it
// again. Tessera settles a comparison only when both sides are IR constants; a
// DenseMatrix's size is a field of the object, so here the guards are emitted
// and LLVM removes them only where it can see the stored size.
//
// The queries are DenseMatrix's own members: Size() (the width) and
// TotalSize() (width * height). Height() and Width() belong to the Operator
// base class, whose lifted `this` is not the DenseMatrix the rules bind, so
// they cannot be called on it. The condition language has comparisons but no
// arithmetic, so "square, n x n" is written Size() == n && TotalSize() == n*n
// with the product as a literal.
//
// When several rules match one call, the one declared LAST is checked first.
// The 3x3 rules are declared after the 2x2 ones for that reason: every
// ExaConstit site is 3x3.
//
// Needed alongside the rules: the explicit instantiations below.
// kernels::Mult and kernels::MultAtB are templates, and a translation unit that
// only calls mfem::Mult never instantiates them, so without these the rules'
// right-hand sides have no definition and apply-pdl refuses them.
#ifndef MFEM_TESSERA_MFEM_DENSE_RULES_HPP
#define MFEM_TESSERA_MFEM_DENSE_RULES_HPP

#include "linalg/densemat.hpp"
#include "linalg/kernels.hpp"

#ifdef TESSERA_ENABLE_ANNOTATIONS

template void mfem::kernels::Mult<mfem::real_t, mfem::real_t, mfem::real_t>(
   int, int, int, const mfem::real_t *, const mfem::real_t *, mfem::real_t *);
template void mfem::kernels::MultAtB<mfem::real_t, mfem::real_t, mfem::real_t>(
   int, int, int, const mfem::real_t *, const mfem::real_t *, mfem::real_t *);

// ---------------------------------------------------------------------------
// y = x; y.Invert()  ->  CalcInverse(x, y)          x and y n x n, n <= 3
// ---------------------------------------------------------------------------
//
// MFEM's closed-form small inverse is CalcInverse(a, inva) (n = 1, 2, 3; the
// adjugate over the determinant). It is out of place and not alias-safe -- the
// 3x3 adjugate writes inva while still reading a -- so it cannot replace a
// bare in-place Invert(). What it replaces is the copy-then-invert idiom, which
// is what ExaConstit writes (mechanics_umat.cpp: `f_beg_invr = f_beg;
// f_beg_invr.Invert();`). y's size is checked as well as x's because
// CalcInverse, unlike operator=, does not resize its output.
//
// DOES NOT FIRE YET (2026-09-30). After lifting, the pair is
//
//     %3:2 = tessera.call @mfem.assign(%y, %x)
//     llvm.store %3#0, %yaddr            <- dead: overwritten below, unread
//     %4 = tessera.call @mfem.invert(%3#0)
//     llvm.store %4, %yaddr
//
// and tessera-apply-pdl counts the dead store as a use of assign's result
// outside the match: "the matched call to 'mfem.assign' has side effects and
// its results are also used outside the matched expression". It fires once
// apply-pdl ignores a store that the matched root's own store overwrites with
// no read in between (the same liveness question that blocks
// mfem_inv_solve_bench.cpp).
//
// Known gap once it fires: `y = y; y.Invert()` would become CalcInverse(y, y),
// which aliases. The condition cannot exclude it -- conditions compare
// integers and floats, not pointers -- and whether x and y lift to one SSA
// value depends on how they were loaded.
//
// Behaviour on singular input changes: Invert() calls mfem_error, CalcInverse
// checks only under MFEM_DEBUG and otherwise returns inf/NaN, as it does
// everywhere else MFEM uses it (every element Jacobian inverse).
#pragma optimize "if ((mfem.size(x) == 3 && mfem.total_size(x) == 9) || (mfem.size(x) == 2 && mfem.total_size(x) == 4) || (mfem.size(x) == 1 && mfem.total_size(x) == 1)) && mfem.size(y) == mfem.size(x) && mfem.total_size(y) == mfem.total_size(x), mfem.invert(mfem.assign(y, x)) -> mfem.calc_inverse(x, y)"

// ---------------------------------------------------------------------------
// Mult(b, c, a)     ->  kernels::Mult(n, n, n, ...)      all n x n, n = 2, 3
// MultAtB(A, B, C)  ->  kernels::MultAtB(n, n, n, ...)   all n x n, n = 2, 3
// ---------------------------------------------------------------------------
//
// Under MFEM_USE_LAPACK every DenseMatrix product in densemat.cpp is a dgemm
// call, whatever the size; deal.II gates its equivalents on n*m*k > 300 because
// "it is usually not efficient to use BLAS for very small matrices". MFEM's
// own non-LAPACK path is kernels::Mult / kernels::MultAtB, which are valid at
// every size, so the condition is a choice of where they win, not a
// precondition. With the sizes as literals they unroll completely.
//
// kernels::Mult takes (height of a, width of a, width of b, b, c, a) as raw
// pointers and returns nothing, while mfem.mult yields the updated `a`, so the
// right-hand side calls the kernel for its effect and then yields `a`: the
// same DenseMatrix, whose entries the kernel has written through Data().
//
// Only all-square shapes are covered. A general shape needs the height,
// which is TotalSize() / Size() -- not expressible without arithmetic -- so
// ExaConstit's MultAtB(PMatI, DS, f_end), with PMatI and DS 8 x 3, keeps the
// original call. Without LAPACK (ExaConstit's MFEM) mfem::Mult already runs
// kernels::Mult out of line, so there the rewrite inlines it and fixes its
// sizes, and no more.
#pragma optimize "if mfem.size(a) == 2 && mfem.total_size(a) == 4 && mfem.size(b) == 2 && mfem.total_size(b) == 4 && mfem.size(c) == 2 && mfem.total_size(c) == 4, mfem.mult(b, c, a) -> mfem.kernels_mult(2, 2, 2, mfem.data(b), mfem.data(c), mfem.data(a)); a"
#pragma optimize "if mfem.size(A) == 2 && mfem.total_size(A) == 4 && mfem.size(B) == 2 && mfem.total_size(B) == 4 && mfem.size(C) == 2 && mfem.total_size(C) == 4, mfem.mult_at_b(A, B, C) -> mfem.kernels_mult_at_b(2, 2, 2, mfem.data(A), mfem.data(B), mfem.data(C)); C"
#pragma optimize "if mfem.size(a) == 3 && mfem.total_size(a) == 9 && mfem.size(b) == 3 && mfem.total_size(b) == 9 && mfem.size(c) == 3 && mfem.total_size(c) == 9, mfem.mult(b, c, a) -> mfem.kernels_mult(3, 3, 3, mfem.data(b), mfem.data(c), mfem.data(a)); a"
#pragma optimize "if mfem.size(A) == 3 && mfem.total_size(A) == 9 && mfem.size(B) == 3 && mfem.total_size(B) == 9 && mfem.size(C) == 3 && mfem.total_size(C) == 9, mfem.mult_at_b(A, B, C) -> mfem.kernels_mult_at_b(3, 3, 3, mfem.data(A), mfem.data(B), mfem.data(C)); C"

// ---------------------------------------------------------------------------
// MultABt(A, A, C)  ->  MultAAt(A, C)
// ---------------------------------------------------------------------------
//
// A times its own transpose. MultAAt computes one triangle and mirrors it; it
// is MFEM's own function, valid at every size, so the rule is unconditional.
// Reached as MultABt(F, F, B) in ExaConstit (mechanics_umat.cpp:269 and
// utilities/strain_measures.hpp:451).
//
// A repeated variable on the left makes the match require the same SSA value
// in both positions. That holds for a local matrix, which mem2reg reduces to
// one value: CalcLogStrainIncrement's MultABt(F_hat, F_hat, B_hat) is
// rewritten. It does NOT hold for a matrix reached through a reference
// parameter: llvm-to-tessera lifts each :val=in operand with its own llvm.load,
// so strain_measures.hpp's CalcLogStrain(E, F) reaches the matcher as
// mult_abt(%0, %1, %2), %0 and %1 two loads of F, and is left alone. Neither
// function is called on ExaConstit's UMAT path, which uses the Eulerian
// strains; ModelSetup's one MultABt, in CalcPolarDecompDefGrad, multiplies two
// different matrices.
#pragma optimize "mfem.mult_abt(A, A, C) -> mfem.mult_aat(A, C)"

#endif // TESSERA_ENABLE_ANNOTATIONS

// NOT HERE, ON PURPOSE: mfem.mult(mfem.invert(a), b, x) -> mfem.linear_solve(...)
// lives in mfem_inv_solve_bench.cpp; it has not settled, and it would compete
// with the mfem.mult rules above for the same Mult call.

#endif // MFEM_TESSERA_MFEM_DENSE_RULES_HPP
