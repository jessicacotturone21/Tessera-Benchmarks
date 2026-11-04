#ifndef TESSERA_LAPACK_H
#define TESSERA_LAPACK_H

/*
 * The inv(A) @ x -> solve(A, x) rewrite rule.
 *
 * This header used to also carry standalone redeclarations of LAPACKE_dgetrf /
 * LAPACKE_dgetri / LAPACKE_dgesv / cblas_dgemv with the tessera_op attributes
 * attached, because CBLAS implementations disagree about their own types
 * (CBLAS_LAYOUT vs CBLAS_ORDER, CBLAS_INT vs int) and an annotated
 * *redeclaration* would have to match the installed prototype exactly.
 *
 * The attributes now live on the real declarations instead, in
 * $OPENBLAS/include/lapacke.h (dgesv, dgetrf, dgetri) and
 * $OPENBLAS/include/cblas.h (dgemv), each under #ifdef
 * TESSERA_ENABLE_ANNOTATIONS. That matches how MPFR and MFEM are annotated --
 * in the library's own header, guarded by a define -- and it makes the
 * type-matching problem disappear rather than working around it: there is
 * nothing left to match. The old arrangement relied on
 * (int, int, blasint...) being ABI-identical to
 * (enum CBLAS_ORDER, enum CBLAS_TRANSPOSE, int...), which is true on this
 * build but is a coincidence to be leaning on, and it forced the restriction
 * that no TU could include both this header and the real ones.
 *
 * So: include <lapacke.h> and <cblas.h> normally, include this for the rule,
 * and compile the calling TU with -DTESSERA_ENABLE_ANNOTATIONS.
 *
 * NO LIBRARY REBUILD IS NEEDED. The attributes are on declarations, so they
 * attach when the *calling* TU is compiled, and the rewritten call site is in
 * that TU. libopenblas is linked stock and untouched -- the same arrangement
 * as MFEM (annotation on DenseMatrix::Invert() in a header, stock libmfem.a)
 * and MPFR (annotations in src/mpfr.h, one shared annotation-free libmpfr.a).
 * Without the define the headers are byte-for-byte stock in effect, so other
 * software on this machine that includes them is unaffected.
 *
 * lapack_int is 32-bit in a default OpenBLAS build. With INTERFACE64=1 it and
 * blasint both widen; the rule is unchanged but the annotations should be
 * re-checked.
 */

/*
 * The rewrite: inv(A) @ x  ->  solve(A, x)
 *
 * Read the match side outward: getrf factors `a`, getri turns those factors
 * into an explicit inverse, gemv multiplies that inverse by `x`. The whole
 * sequence is replaced by a single gesv on the original `a`.
 *
 * Notes on what this rule does and does not constrain:
 *
 *   - alpha and beta are bound but unconstrained. The rewrite is only valid
 *     for alpha=1.0, beta=0.0; the grammar has integer literals only, so
 *     floating-point values cannot be pinned. This is the single clearest
 *     argument for adding typed literals / guard clauses.
 *
 *   - piv1 (getri's pivot input) is not tied to piv0 (getrf's pivot output).
 *     A nested call in the grammar denotes result 0 of the matched op, so
 *     getrf's second result cannot be named. The match is looser than ideal.
 *
 *   - `trans` is unconstrained, so this also matches the transposed gemv,
 *     for which the rewrite is wrong. Same fix as alpha/beta.
 *
 *   - nrhs and ldb on the replacement need to be 1: one right-hand side, and
 *     for a row-major n-by-1 matrix the leading dimension is 1. They are NOT
 *     spelled as literal 1. Writing them that way makes the rewrite synthesize
 *     constants inside pdl.rewrite, which PDL rejects outright --
 *     llvm.mlir.constant has no InferTypeOpInterface -- and the rule fails to
 *     build with
 *
 *       'pdl.operation' op must have inferable or constrained result types
 *       when nested within `pdl.rewrite`
 *
 *     the same wall mpfr_mul_shift_bench.c hit and documents. The fix is the
 *     same: bind a value on the left and reuse it on the right rather than
 *     conjuring one. gemv's incx and incy are both 1 in this pattern, so they
 *     stand in for nrhs and ldb.
 *
 *     This trades one unsoundness for another, and the new one is narrower.
 *     Before, nrhs=1 was pinned but nothing checked the gemv was a vector
 *     operation. Now the rewrite is valid exactly when incx == incy == 1, and
 *     for any other stride it produces a gesv with a wrong nrhs. Since incx
 *     and incy cannot be constrained to 1 either, this joins alpha, beta and
 *     trans on the list of things guard clauses would fix.
 */
#ifdef TESSERA_ENABLE_ANNOTATIONS
#pragma optimize "blas.gemv(l2, tr, m2, n2, alpha, lapack.getri(l1, n1, lapack.getrf(l0, m0, n0, a, lda0, piv0), lda1, piv1), lda2, x, incx, beta, y, incy) -> lapack.gesv(l0, n0, incx, a, lda0, piv0, x, incy)"
#endif

#endif /* TESSERA_LAPACK_H */
