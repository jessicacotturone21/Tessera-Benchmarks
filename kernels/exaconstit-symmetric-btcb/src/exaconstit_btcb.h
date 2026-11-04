/* Shared declarations for the ExaConstit B^T C B conditional-rewrite benchmark.
 *
 * Deliberately free of MFEM headers. The benchmark models ExaConstit's element
 * tangent-stiffness assembly arithmetically; it does not link MFEM, because the
 * whole point is to feed a tessera.call a raw double[36] that the `symmetric`
 * predicate can GEP directly. An mfem::DenseMatrix& would point at a
 * {Memory<double>, int, int} struct, and the synthesized check would read the
 * pointer bits as doubles.
 */
#ifndef EXACONSTIT_BTCB_H
#define EXACONSTIT_BTCB_H

#include <stddef.h>

/* Largest n = 3*dof this benchmark handles: hex27 gives dof=27, n=81.
 * Bounds the stack `temp` buffer in every kernel (6*81*8 = 3888 bytes). */
#define EXA_MAX_N 81

/* Voigt dimension. The material tangent is EXA_VOIGT x EXA_VOIGT. */
#define EXA_VOIGT 6

/* ---------------------------------------------------------------------------
 * Storage conventions
 * ---------------------------------------------------------------------------
 * Everything is ROW-MAJOR, which is what tessera.layout declares for C and what
 * emitElement's GEP assumes:
 *
 *   Bt : n x 6   strain-displacement operator, Bt[row*6 + col]
 *   C  : 6 x 6   material tangent,             C[p*6 + q]       <- the predicate's operand
 *   K  : n x n   element stiffness,            K[i*n + j]       accumulated into
 *
 * n == 3*dof. The dof blocks of Bt partition its rows: rows [0,dof) are x-dofs,
 * [dof,2dof) y-dofs, [2dof,3dof) z-dofs, matching MFEM's [x0..xn, y0..yn, z0..zn]
 * vector ordering. See ExaConstit src/utilities/assembly_ops.hpp:77-104.
 */

/* Structural sparsity of B^T, from GenerateGradMatrix (assembly_ops.hpp:77-104).
 * Each row has EXACTLY 3 nonzeros of 6 -- B is 50% structurally zero, so the
 * sparsity is worth 2x on each product, not 3x.
 *
 *   x-dof row i          -> cols {0, 4, 5}
 *   y-dof row i +  dof   -> cols {1, 3, 5}
 *   z-dof row i + 2*dof  -> cols {2, 3, 4}
 *
 * The zero slots are really stored as 0.0 by the data generator, so the dense
 * kernel below reads them and gets the same answer -- that is what makes the
 * dense/sparse comparison honest rather than a different computation. */
extern const int exa_bt_cols[3][3];

/* ---------------------------------------------------------------------------
 * Kernels (exaconstit_btcb_kernels.c)
 * ---------------------------------------------------------------------------
 * All three accumulate into K and return trace(K).
 *
 * The return value is NOT needed to defeat dead-code elimination: the store
 * through K is an observable side effect, and these kernels live in their own
 * translation unit compiled without LTO, so the caller never sees a body to
 * eliminate. It exists to give the sweep loop a cheap O(n) running checksum and
 * to keep the lowered guard's phi node meaningful. (An earlier note claimed a
 * zero-result tessera.call is not rewritten. That was an artifact of a stale
 * pre-argModes enzymexlamlir-opt; the void case guards correctly. Verified
 * 2026-09-23.)
 *
 * TRACE IS BLIND TO THE SYMMETRY ERROR -- do not use it as a correctness signal.
 * exa_btcb_sym computes the diagonal identically to exa_btcb (its j == i case),
 * so all three kernels return the SAME trace even on a non-symmetric C where
 * their off-diagonal entries disagree by O(1). Measured: at dof=8 the relative
 * off-diagonal disagreement is 9.9e-01 while the traces match to every printed
 * digit. What actually proves correctness is the --verify mode's full-K
 * max-abs-diff, and the end-of-run full-K checksum that exa_report computes
 * outside the timed region. A guard that wrongly took the then-branch would slip
 * straight past a trace comparison.
 *
 * `restrict` is on every pointer in all three kernels, uniformly. Without it the
 * store to K may alias Bt and C, forcing reloads in the inner loop -- which
 * would penalise all three equally, but adds an aliasing confound to a
 * measurement that is about arithmetic. Callers must honour it: K must not
 * overlap Bt or C. The dataset allocator guarantees that.
 *
 * FLOP COUNTS (fused multiply-adds, n = 24 / hex8):
 *
 *   exa_btcb_dense   864 + 3456 = 4320   what MFEM actually runs
 *   exa_btcb         432 + 1728 = 2160   B sparsity only
 *   exa_btcb_sym     432 +  900 = 1332   B sparsity + C symmetry
 *
 * The rule rewrites exa_btcb -> exa_btcb_sym, so the guard's win is
 * 2160/1332 = 1.62x and is attributable to SYMMETRY ALONE. exa_btcb_dense is
 * reported only as context (4320/1332 = 3.24x over production MFEM); folding it
 * into the headline would credit the predicate with the sparsity too.
 *
 * NUMERICAL AGREEMENT (measured, dof = 8 and 27, clang -O2 -march=native):
 *
 *   dense vs sparse   ~1.4e-16    both C's
 *   sparse vs sym     ~1.4e-16    symmetric C: summation order only
 *   sparse vs sym     ~1e-01      non-symmetric C: wrong by construction
 *
 * Skipping a structural zero drops a `+ x*0.0` term while the surviving terms
 * keep their relative order, so in plain IEEE arithmetic dense and sparse agree
 * BIT FOR BIT -- confirmed: building with -ffp-contract=off gives exactly
 * 0.000e+00. The ~1.4e-16 above is entirely clang's default
 * -ffp-contract=fast, which emits vfmadd (290 of them in this TU) and so rounds
 * the two loop shapes differently. Contraction is left on: it is the realistic
 * default and both arms get it identically. Do not quote "bit-identical"
 * without also quoting the flag.
 */

/* Dense: mirrors mfem::MultABt(tan_stiff, grad_trans, temp) followed by
 * mfem::AddMult(grad_trans, temp, elmat), the two calls at ExaConstit
 * src/fem_operators/mechanics_integrators.cpp:143-146. Reads B's structural
 * zeros like MFEM does. */
double exa_btcb_dense(const double *restrict Bt, const double *restrict C,
                      double *restrict K, long n);

/* Sparse-general: skips B's structural zeros, makes no assumption about C.
 * This is the rule's left-hand side. */
double exa_btcb(const double *restrict Bt, const double *restrict C,
                double *restrict K, long n);

/* Sparse-symmetric: additionally assumes C is symmetric, so K is too, and
 * computes only the upper triangle. WRONG BY CONSTRUCTION on a non-symmetric C
 * -- that is what makes the guard load-bearing rather than decorative, and the
 * --verify mode asserts the disagreement. */
double exa_btcb_sym(const double *restrict Bt, const double *restrict C,
                    double *restrict K, long n);

#endif /* EXACONSTIT_BTCB_H */
