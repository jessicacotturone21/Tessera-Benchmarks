/* Tessera annotations for hypre's l1-Jacobi relaxation (AMG proxy app).
   Injected with -include, so hypre's sources are not edited.

   Rule: a single l1-Jacobi sweep, u += w D^{-1} (f - A u), on a u that is
   all zeros is u = w D^{-1} f: no matrix-vector product. The helper checks
   for zero at run time, since the call sits in the sweep loop and only the
   first sweep of each level starts from the zero vector the cycle (or PCG)
   just set. Active only with -DHYPRE_TESSERA. */
#ifndef HYPRE_TESSERA_H
#define HYPRE_TESSERA_H
#include "_hypre_parcsr_ls.h"

#ifdef HYPRE_TESSERA
HYPRE_Int hypre_ParCSRRelax(hypre_ParCSRMatrix *A, hypre_ParVector *f,
                            HYPRE_Int relax_type, HYPRE_Int relax_times,
                            HYPRE_Real *l1_norms, HYPRE_Real relax_weight,
                            HYPRE_Real omega, HYPRE_Real max_eig_est,
                            HYPRE_Real min_eig_est, HYPRE_Int cheby_order,
                            HYPRE_Real cheby_fraction, hypre_ParVector *u,
                            hypre_ParVector *v, hypre_ParVector *z)
    __attribute__((
        tessera_op("hypre.relax(A, f, relax_type, relax_times, l1_norms, "
                   "relax_weight, omega, max_eig_est, min_eig_est, "
                   "cheby_order, cheby_fraction, u, v, z)")));

/* The original, called through a pointer so the rule doesn't match it. */
static HYPRE_Int (*volatile tl_relax_impl)(
    hypre_ParCSRMatrix *, hypre_ParVector *, HYPRE_Int, HYPRE_Int, HYPRE_Real *,
    HYPRE_Real, HYPRE_Real, HYPRE_Real, HYPRE_Real, HYPRE_Int, HYPRE_Real,
    hypre_ParVector *, hypre_ParVector *,
    hypre_ParVector *) = hypre_ParCSRRelax;

__attribute__((tessera_op("tl.relax_zero_guess(A, f, relax_type, relax_times, "
                          "l1_norms, relax_weight, omega, max_eig_est, "
                          "min_eig_est, cheby_order, cheby_fraction, u, v, z)"),
               noinline)) static HYPRE_Int
tl_relax_zero_guess(hypre_ParCSRMatrix *A, hypre_ParVector *f,
                    HYPRE_Int relax_type, HYPRE_Int relax_times,
                    HYPRE_Real *l1_norms, HYPRE_Real relax_weight,
                    HYPRE_Real omega, HYPRE_Real max_eig_est,
                    HYPRE_Real min_eig_est, HYPRE_Int cheby_order,
                    HYPRE_Real cheby_fraction, hypre_ParVector *u,
                    hypre_ParVector *v, hypre_ParVector *z) {
  if (relax_type == 1 && relax_times == 1 && l1_norms) {
    HYPRE_Real *ud = hypre_VectorData(hypre_ParVectorLocalVector(u));
    HYPRE_Int n = hypre_VectorSize(hypre_ParVectorLocalVector(u)), i;
    for (i = 0; i < n; i++)
      if (ud[i] != 0.0)
        break;
    if (i == n) {
      HYPRE_Real *fd = hypre_VectorData(hypre_ParVectorLocalVector(f));
      for (i = 0; i < n; i++)
        ud[i] += (relax_weight * fd[i]) / l1_norms[i];
      return 0;
    }
  }
  return tl_relax_impl(A, f, relax_type, relax_times, l1_norms, relax_weight,
                       omega, max_eig_est, min_eig_est, cheby_order,
                       cheby_fraction, u, v, z);
}

#pragma optimize                                                               \
    "if relax_type == 1 && relax_times == 1, hypre.relax(A, f, relax_type, relax_times, l1_norms, relax_weight, omega, max_eig_est, min_eig_est, cheby_order, cheby_fraction, u, v, z) -> tl.relax_zero_guess(A, f, relax_type, relax_times, l1_norms, relax_weight, omega, max_eig_est, min_eig_est, cheby_order, cheby_fraction, u, v, z)"
#endif
#endif
