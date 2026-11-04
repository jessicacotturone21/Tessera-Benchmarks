/* Solver dispatch under a symmetry guard -- the "C" benchmark.
 *
 * WHY THIS SITE
 *
 * ExaConstit picks its Krylov solver from a TOML option and DEFAULTS TO CG
 * (src/options/option_parser_v2.hpp:592), while nothing anywhere checks the
 * symmetry CG requires. The tangent it builds the operator from is symmetric on
 * elastic steps and under associative flow, and generally NOT symmetric in
 * crystal plasticity. So the default is an unchecked assumption: correct for
 * most steps, silently wrong for the rest.
 *
 * A tessera guard turns that into a checked dispatch:
 *
 *   if symmetric(C), exa.solve(C, b, x, nelem) -> exa.solve_cg(C, b, x, nelem)
 *
 * with the unguarded path being GMRES, which is correct either way.
 *
 * WHY THIS SITE AND NOT THE ELEMENT KERNEL
 *
 * The element-level attempt (exaconstit_btcb.h) measured 1.10x at best and a
 * LOSS at hex27, because B^T C B is memory-bound: the triangular loop skips half
 * the arithmetic but the mirror puts back every store, and stores were the
 * bottleneck. Symmetry only paid there if K stayed packed -- a representation
 * change a call-for-call rewrite cannot make safely.
 *
 * Here the payoff is structural instead of arithmetic, so none of that applies:
 *
 *   CG       keeps 3 vectors, does 2 dot products + 3 axpys per iteration.
 *   GMRES(m) keeps m+1 vectors and orthogonalizes against all of them, so
 *            iteration j costs O(j * ndof) and a restart cycle costs
 *            O(m^2 * ndof) on top of m operator applies.
 *
 * That is a difference in COMPLEXITY, not a constant factor, and it does not
 * evaporate at small sizes the way a halved flop count did. The check is 15
 * comparisons on a 6x6, amortized over an entire linear solve -- hundreds of
 * iterations, each touching ndof doubles. This is the strongest form of the
 * amortization argument available in this code.
 *
 * THE OPERATOR
 *
 * ExaConstit's own partial-assembly Jacobian action, transcribed in
 * exaconstit_pa_kernels.c -- see exaconstit_pa.h. `pa` is an exa_pa* handle
 * holding the mesh, shape derivatives, jacobians and the D tensor. The solvers
 * call AssembleGradPA's setup themselves, because that is where the tangent
 * enters and the tangent is what the guard tests.
 *
 * VERIFIED, not assumed: the operator's asymmetry is 2.9e-15 for a symmetric
 * tangent and 2.3e-2 for a tangent 2.0e-2 asymmetric (exa_pa_check_symmetry,
 * probing x^T A y - y^T A x). So A is symmetric exactly when cmat is, which is
 * the premise the rewrite rests on.
 */
#ifndef EXACONSTIT_SOLVE_H
#define EXACONSTIT_SOLVE_H

#define EXA_VOIGT 6      /* dofs per element: 2 nodes x 3 components */
#define EXA_GMRES_M 30   /* restart depth; ExaConstit-scale default */


/* ---------------------------------------------------------------------------
 * The two arms of the rewrite.
 * ---------------------------------------------------------------------------
 * Both solve A x = b to ||r|| <= tol*||b||, starting from x = 0, and return the
 * iteration count as a double (operator applies, so the two are comparable).
 * A negative return means the solver hit `maxit` without converging.
 *
 * C is passed rather than Ke because C is what the predicate tests and what
 * carries tessera.layout -- it must point at 36 contiguous doubles, which an
 * mfem::DenseMatrix& would not.
 *
 * exa_solve_cg is WRONG BY CONSTRUCTION on a non-symmetric operator: CG's
 * short recurrence assumes symmetry, and it stagnates or diverges without it.
 * That is what makes the guard load-bearing here, and --verify demonstrates it.
 */
double exa_solve(const double *restrict C, const double *restrict b,
                 double *restrict x, void *pa, long maxit, double tol);

double exa_solve_cg(const double *restrict C, const double *restrict b,
                    double *restrict x, void *pa, long maxit, double tol);

#endif /* EXACONSTIT_SOLVE_H */
