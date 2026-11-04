#ifndef GRAM_H
#define GRAM_H

/*
 * A small library that forms regularized Gram matrices, the matrix of a
 * ridge-regression or kernel-ridge solve.
 *
 * Its header states what every call produces: G = V^T V + lambda I is SPD for
 * any V once lambda > 0 (V^T V is positive semidefinite, and the shift makes
 * every eigenvalue at least lambda), and form_gram_matrix rejects any other
 * lambda. So the guarantee is the library's to give, and a program that calls
 * it and then solves with G needs no annotation of its own: LAPACK's rule
 * (lapacke.h) sees SPD at its LAPACKE_dgesv call and solves by Cholesky.
 */

/* noescape: the matrix returned is new, so nothing that later writes V can
   change it. */
#ifdef GRAM_ENABLE_TESSERA_ANNOTATIONS
#define GRAM_NOESCAPE __attribute__((noescape))
#else
#define GRAM_NOESCAPE
#endif
#ifdef GRAM_ENABLE_TESSERA_ANNOTATIONS
__attribute__((tessera_guarantees("SPD")))
#endif
/* A new n x n matrix (row-major, free() it), V^T V + lambda I for V k x n,
   row-major. Aborts unless lambda > 0. */
double *form_gram_matrix(int k, int n, GRAM_NOESCAPE const double *V,
                         double lambda);

#endif
