/* The three B^T C B kernels. See exaconstit_btcb.h for storage conventions,
 * flop counts and the attribution argument.
 *
 * WHY THIS SITE
 *
 * ExaConstit assembles an element tangent stiffness K += B^T C B at every
 * quadrature point of every element, on every Newton iteration
 * (ExaNLFIntegrator::AssembleElementGrad, src/fem_operators/
 * mechanics_integrators.cpp:90-150). C is the 6x6 material tangent that
 * ExaCMech returns; it is symmetric on elastic steps and for associative
 * plasticity, generally non-symmetric in crystal plasticity.
 *
 * When C is symmetric, K is too:
 *
 *   K[i][j] = sum_{p,q} Bt[i][p] C[p][q] Bt[j][q]
 *   K[j][i] = sum_{p,q} Bt[i][p] C[q][p] Bt[j][q]   (relabel p <-> q)
 *
 * so K[i][j] == K[j][i] exactly when C[p][q] == C[q][p]. Nothing in the LLVM IR
 * of a tangent says "symmetric" -- the producer is an opaque library call, and
 * the property is a fact about the constitutive model, not about the code. That
 * is the gap the tessera `symmetric` predicate fills.
 *
 * WHAT MAKES THE COMPARISON HONEST
 *
 * All three kernels read the same Bt, including the structural zeros, and
 * accumulate into K the same way. They differ only in which arithmetic they
 * skip. exa_btcb_dense is not a strawman: it is the loop nest MFEM's MultABt
 * and AddMult actually execute.
 */

#include "exaconstit_btcb.h"

/* Nonzero column indices of B^T per dof block -- see the header. Definition
 * lives here so the tables cannot drift from the kernels that index them. */
const int exa_bt_cols[3][3] = {
    {0, 4, 5}, /* x-dofs: rows [0, dof)      */
    {1, 3, 5}, /* y-dofs: rows [dof, 2*dof)  */
    {2, 3, 4}, /* z-dofs: rows [2*dof, 3*dof) */
};

/* ------------------------------------------------------------------------- */
/* Dense -- what MFEM runs.                                                   */
/* ------------------------------------------------------------------------- */
double exa_btcb_dense(const double *restrict Bt, const double *restrict C,
                      double *restrict K, long n) {
    double temp[EXA_VOIGT * EXA_MAX_N];

    /* temp = C * B, i.e. mfem::MultABt(tan_stiff, grad_trans, temp).
     * 6 * n * 6 FMA. */
    for (long p = 0; p < EXA_VOIGT; ++p) {
        for (long j = 0; j < n; ++j) {
            double s = 0.0;
            for (long q = 0; q < EXA_VOIGT; ++q) {
                s += C[p * EXA_VOIGT + q] * Bt[j * EXA_VOIGT + q];
            }
            temp[p * n + j] = s;
        }
    }

    /* K += B^T * temp, i.e. mfem::AddMult(grad_trans, temp, elmat).
     * n * n * 6 FMA. */
    for (long i = 0; i < n; ++i) {
        for (long j = 0; j < n; ++j) {
            double s = 0.0;
            for (long q = 0; q < EXA_VOIGT; ++q) {
                s += Bt[i * EXA_VOIGT + q] * temp[q * n + j];
            }
            K[i * n + j] += s;
        }
    }

    double tr = 0.0;
    for (long i = 0; i < n; ++i) {
        tr += K[i * n + i];
    }
    return tr;
}

/* ------------------------------------------------------------------------- */
/* Sparse-general -- the rule's left-hand side.                               */
/* ------------------------------------------------------------------------- */
double exa_btcb(const double *restrict Bt, const double *restrict C,
                double *restrict K, long n) {
    double temp[EXA_VOIGT * EXA_MAX_N];
    const long dof = n / 3;

    /* temp[:,j] = C * Bt[j,:], touching only j's three nonzero columns.
     * n * 6 * 3 FMA. */
    for (long j = 0; j < n; ++j) {
        const int *jc = exa_bt_cols[j / dof];
        const double b0 = Bt[j * EXA_VOIGT + jc[0]];
        const double b1 = Bt[j * EXA_VOIGT + jc[1]];
        const double b2 = Bt[j * EXA_VOIGT + jc[2]];
        for (long p = 0; p < EXA_VOIGT; ++p) {
            temp[p * n + j] = C[p * EXA_VOIGT + jc[0]] * b0 +
                              C[p * EXA_VOIGT + jc[1]] * b1 +
                              C[p * EXA_VOIGT + jc[2]] * b2;
        }
    }

    /* K += B^T * temp, again only over i's three nonzero columns.
     * n * n * 3 FMA. */
    for (long i = 0; i < n; ++i) {
        const int *ic = exa_bt_cols[i / dof];
        const double a0 = Bt[i * EXA_VOIGT + ic[0]];
        const double a1 = Bt[i * EXA_VOIGT + ic[1]];
        const double a2 = Bt[i * EXA_VOIGT + ic[2]];
        for (long j = 0; j < n; ++j) {
            K[i * n + j] += a0 * temp[ic[0] * n + j] +
                            a1 * temp[ic[1] * n + j] +
                            a2 * temp[ic[2] * n + j];
        }
    }

    double tr = 0.0;
    for (long i = 0; i < n; ++i) {
        tr += K[i * n + i];
    }
    return tr;
}

/* ------------------------------------------------------------------------- */
/* Sparse-symmetric -- the rule's right-hand side.                            */
/*                                                                            */
/* PRECONDITION: C is symmetric. Producing a wrong answer otherwise is the     */
/* point -- it is what the guard is protecting, and --verify asserts it.       */
/* ------------------------------------------------------------------------- */
double exa_btcb_sym(const double *restrict Bt, const double *restrict C,
                    double *restrict K, long n) {
    double temp[EXA_VOIGT * EXA_MAX_N];
    const long dof = n / 3;

    /* Identical to exa_btcb's first product: n * 6 * 3 FMA. Symmetry buys
     * nothing here -- temp is n-wide and not square, so there is no triangle
     * to skip. The whole saving is in the second product. */
    for (long j = 0; j < n; ++j) {
        const int *jc = exa_bt_cols[j / dof];
        const double b0 = Bt[j * EXA_VOIGT + jc[0]];
        const double b1 = Bt[j * EXA_VOIGT + jc[1]];
        const double b2 = Bt[j * EXA_VOIGT + jc[2]];
        for (long p = 0; p < EXA_VOIGT; ++p) {
            temp[p * n + j] = C[p * EXA_VOIGT + jc[0]] * b0 +
                              C[p * EXA_VOIGT + jc[1]] * b1 +
                              C[p * EXA_VOIGT + jc[2]] * b2;
        }
    }

    /* Upper triangle only, mirrored. n*(n+1)/2 * 3 FMA; the mirror store costs
     * no arithmetic. */
    for (long i = 0; i < n; ++i) {
        const int *ic = exa_bt_cols[i / dof];
        const double a0 = Bt[i * EXA_VOIGT + ic[0]];
        const double a1 = Bt[i * EXA_VOIGT + ic[1]];
        const double a2 = Bt[i * EXA_VOIGT + ic[2]];
        for (long j = i; j < n; ++j) {
            const double s = a0 * temp[ic[0] * n + j] +
                             a1 * temp[ic[1] * n + j] +
                             a2 * temp[ic[2] * n + j];
            K[i * n + j] += s;
            if (j != i) {
                K[j * n + i] += s;
            }
        }
    }

    double tr = 0.0;
    for (long i = 0; i < n; ++i) {
        tr += K[i * n + i];
    }
    return tr;
}
