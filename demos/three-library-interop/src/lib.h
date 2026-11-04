#ifndef INTEROP_LIB_H
#define INTEROP_LIB_H

/*
 * A small helper library for interop_bench.c: two routines that build
 * matrices, one sparse (PETSc) and one dense. Each always produces a
 * symmetric positive definite matrix, so its header says so, and the solver
 * libraries' rules (petscksp.h, lapacke.h) can act on it in any program that
 * calls them. Annotations are on with -DLIB_ENABLE_TESSERA_ANNOTATIONS.
 */

#include <petscmat.h>

#ifdef LIB_ENABLE_TESSERA_ANNOTATIONS
__attribute__((tessera_guarantees("SPD(A)")))
#endif
/* The 5-point Laplacian with Dirichlet boundaries on an m x m grid of
   interior points (4 on the diagonal, -1 to each neighbour), into A, which
   must be m^2 x m^2 and preallocated. SPD: symmetric, irreducibly diagonally
   dominant. */
PetscErrorCode assemble_laplacian(Mat A, PetscInt m);

/* noescape: the matrix returned is new, so nothing that later writes V can
   change it. */
#ifdef LIB_ENABLE_TESSERA_ANNOTATIONS
#define LIB_NOESCAPE __attribute__((noescape))
#else
#define LIB_NOESCAPE
#endif
#ifdef LIB_ENABLE_TESSERA_ANNOTATIONS
__attribute__((tessera_guarantees("SPD")))
#endif
/* A new n x n matrix (row-major, free() it), V^T V + lambda I for V k x n,
   row-major. SPD for any V: V^T V is positive semidefinite and lambda > 0
   shifts every eigenvalue up by lambda. Aborts unless lambda > 0. */
double *form_gram_matrix(int k, int n, LIB_NOESCAPE const double *V,
                         double lambda);

#endif
