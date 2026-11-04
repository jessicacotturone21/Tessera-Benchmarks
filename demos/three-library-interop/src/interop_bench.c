/*
 * One computation, three libraries from three domains. Each library's rule
 * is in its own header, and this file has no annotations:
 *
 *   1. PETSc (sparse iterative solvers): solve -Laplace(u) = f on the unit
 *      square, f = 2 pi^2 sin(pi x) sin(pi y), by 5-point finite differences
 *      on an m x m interior grid. lib.h guarantees that assemble_laplacian
 *      gives an SPD matrix, and petscksp.h's rule then solves with CG + ICC
 *      instead of PETSc's default GMRES + ILU.
 *
 *   2. LAPACK (dense linear algebra): fit a smooth surrogate
 *      s(x, y) = sum c_ab T_a(2x - 1) T_b(2y - 1), a + b <= d, to u by ridge
 *      regression, (V^T V + lambda I) c = V^T u. lib.h guarantees that the
 *      Gram matrix is SPD, and lapacke.h's rule solves with Cholesky
 *      (LAPACKE_dposv) instead of LU (LAPACKE_dgesv).
 *
 *   3. MPFR (multiple precision): the surrogate's relative L2 misfit
 *      |u - s| / |u|, by Simpson's rule in 256-bit arithmetic. Simpson's
 *      weights are products of 2 and 4; each weight class is summed apart
 *      and multiplied once by its literal weight, 4, 8 or 16. mpfr.h's rule
 *      (what its mpfr_mul_ui macro does, as a rule) turns those into
 *      exponent shifts, mpfr_mul_2ui, settled at compile time. Built with
 *      -DMPFR_USE_NO_MACRO, so that it is the rule and not the macro.
 *
 *   interop_bench [-m 151] [-d 24]
 *
 * Prints the time of each step, the solver PETSc used, and the results.
 */
#include "lib.h"

#include <cblas.h>
#include <lapacke.h>
#include <math.h>
#include <mpfr.h>
#include <petscksp.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Chebyshev polynomials T_0 .. T_d at t. */
static void chebyshev(int d, double t, double *T) {
  T[0] = 1.0;
  if (d > 0) T[1] = t;
  for (int a = 2; a <= d; a++) T[a] = 2.0 * t * T[a - 1] - T[a - 2];
}

int main(int argc, char **argv) {
  PetscInt m = 151, d = 24;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &m, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-d", &d, NULL));
  PetscCheck(m % 2 == 1, PETSC_COMM_SELF, PETSC_ERR_USER_INPUT, "Simpson's rule needs an odd m");
  const PetscInt N = m * m;
  const double h = 1.0 / (m + 1);

  /* 1. PETSc: the PDE. */
  Mat A;
  Vec u, f;
  KSP ksp;
  PetscCall(MatCreateSeqAIJ(PETSC_COMM_SELF, N, N, 5, NULL, &A));
  PetscCall(assemble_laplacian(A, m));
  PetscCall(MatCreateVecs(A, &u, &f));
  PetscScalar *fa;
  PetscCall(VecGetArray(f, &fa));
  for (PetscInt i = 0; i < m; i++)
    for (PetscInt j = 0; j < m; j++)
      fa[i * m + j] = h * h * 2.0 * M_PI * M_PI * sin(M_PI * (j + 1) * h) * sin(M_PI * (i + 1) * h);
  PetscCall(VecRestoreArray(f, &fa));
  PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetTolerances(ksp, 1e-12, 1e-50, 1e5, 100000));
  PetscCall(KSPSetFromOptions(ksp));
  double t0 = now();
  PetscCall(KSPSolve(ksp, f, u));
  double t1 = now();

  KSPType ktype;
  PCType ptype;
  PC pc;
  PetscInt its;
  PetscCall(KSPGetType(ksp, &ktype));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCGetType(pc, &ptype));
  PetscCall(KSPGetIterationNumber(ksp, &its));

  const PetscScalar *ua;
  PetscCall(VecGetArrayRead(u, &ua));
  double maxerr = 0;
  for (PetscInt i = 0; i < m; i++)
    for (PetscInt j = 0; j < m; j++)
      maxerr = fmax(maxerr, fabs(ua[i * m + j] - sin(M_PI * (j + 1) * h) * sin(M_PI * (i + 1) * h)));

  /* 2. LAPACK: the surrogate. */
  const int nb = (d + 1) * (d + 2) / 2;
  double *V = malloc(sizeof(double) * N * nb), *s = malloc(sizeof(double) * N);
  double *c = malloc(sizeof(double) * nb), *Tx = malloc(sizeof(double) * (d + 1)),
         *Ty = malloc(sizeof(double) * (d + 1));
  lapack_int *ipiv = malloc(sizeof(lapack_int) * nb);
  for (PetscInt i = 0; i < m; i++)
    for (PetscInt j = 0; j < m; j++) {
      chebyshev(d, 2.0 * (j + 1) * h - 1.0, Tx);
      chebyshev(d, 2.0 * (i + 1) * h - 1.0, Ty);
      double *row = V + (i * m + j) * nb;
      for (int a = 0; a <= d; a++)
        for (int b = 0; a + b <= d; b++) *row++ = Tx[a] * Ty[b];
    }
  double t2 = now();
  double *G = form_gram_matrix(N, nb, V, 1e-8);
  cblas_dgemv(CblasRowMajor, CblasTrans, N, nb, 1.0, V, nb, ua, 1, 0.0, c, 1);
  double t3 = now();
  lapack_int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, nb, 1, G, nb, ipiv, c, 1);
  double t4 = now();
  PetscCheck(info == 0, PETSC_COMM_SELF, PETSC_ERR_LIB, "dense solve failed: info %d", (int)info);
  cblas_dgemv(CblasRowMajor, CblasNoTrans, N, nb, 1.0, V, nb, c, 1, 0.0, s, 1);

  /* 3. MPFR: the misfit, by Simpson's rule. Node k = 1..m has weight 4 if k
     is odd and 2 if even (the boundary nodes, weight 1, have u = 0), so a
     node's weight in 2D is 4, 8 or 16 by the parities of its two indices. */
  double t5 = now();
  mpfr_t r, t, err[4], nrm[4], E, U;
  mpfr_inits2(256, r, t, E, U, (mpfr_ptr)0);
  for (int k = 0; k < 4; k++) {
    mpfr_init2(err[k], 256), mpfr_set_zero(err[k], 1);
    mpfr_init2(nrm[k], 256), mpfr_set_zero(nrm[k], 1);
  }
  for (PetscInt i = 0; i < m; i++)
    for (PetscInt j = 0; j < m; j++) {
      int cls = 2 * ((i + 1) % 2) + (j + 1) % 2; /* 0: 4, 1 and 2: 8, 3: 16 */
      mpfr_set_d(r, ua[i * m + j], MPFR_RNDN);
      mpfr_sub_d(t, r, s[i * m + j], MPFR_RNDN);
      mpfr_sqr(t, t, MPFR_RNDN);
      mpfr_add(err[cls], err[cls], t, MPFR_RNDN);
      mpfr_sqr(r, r, MPFR_RNDN);
      mpfr_add(nrm[cls], nrm[cls], r, MPFR_RNDN);
    }
  /* sum of weight x class sum, times h^2 / 9 */
  mpfr_add(err[1], err[1], err[2], MPFR_RNDN);
  mpfr_mul_ui(err[0], err[0], 4, MPFR_RNDN);
  mpfr_mul_ui(err[1], err[1], 8, MPFR_RNDN);
  mpfr_mul_ui(err[3], err[3], 16, MPFR_RNDN);
  mpfr_add(E, err[0], err[1], MPFR_RNDN);
  mpfr_add(E, E, err[3], MPFR_RNDN);
  mpfr_mul_d(E, E, h * h, MPFR_RNDN);
  mpfr_div_ui(E, E, 9, MPFR_RNDN);
  mpfr_add(nrm[1], nrm[1], nrm[2], MPFR_RNDN);
  mpfr_mul_ui(nrm[0], nrm[0], 4, MPFR_RNDN);
  mpfr_mul_ui(nrm[1], nrm[1], 8, MPFR_RNDN);
  mpfr_mul_ui(nrm[3], nrm[3], 16, MPFR_RNDN);
  mpfr_add(U, nrm[0], nrm[1], MPFR_RNDN);
  mpfr_add(U, U, nrm[3], MPFR_RNDN);
  mpfr_mul_d(U, U, h * h, MPFR_RNDN);
  mpfr_div_ui(U, U, 9, MPFR_RNDN);
  mpfr_div(E, E, U, MPFR_RNDN);
  mpfr_sqrt(E, E, MPFR_RNDN);
  double t6 = now();

  PetscCall(PetscPrintf(PETSC_COMM_SELF, "solver %s %s iterations %" PetscInt_FMT "\n", ktype, ptype, its));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "time pde %.6f gram %.6f dense_solve %.6f mpfr %.6f\n", t1 - t0, t3 - t2,
                        t4 - t3, t6 - t5));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "result max_pde_error %.6e coefficients %d c00 %.12e\n", maxerr, nb, c[0]));
  mpfr_printf("result surrogate_misfit %.12Re\n", E);

  mpfr_clears(r, t, E, U, (mpfr_ptr)0);
  for (int k = 0; k < 4; k++) mpfr_clear(err[k]), mpfr_clear(nrm[k]);
  free(G), free(V), free(s), free(c), free(Tx), free(Ty), free(ipiv);
  PetscCall(VecRestoreArrayRead(u, &ua));
  PetscCall(VecDestroy(&u));
  PetscCall(VecDestroy(&f));
  PetscCall(MatDestroy(&A));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(PetscFinalize());
  return 0;
}
