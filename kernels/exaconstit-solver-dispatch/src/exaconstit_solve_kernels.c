/* CG and GMRES(m) over ExaConstit's ACTUAL partial-assembly operator.
 *
 * The operator is exa_pa_apply (exaconstit_pa_kernels.c), a transcription of
 * AddMultGradPA -- the Jacobian action ExaConstit runs once per Krylov iteration
 * of every Newton step. Nothing about the operator is modelled here; only the
 * mesh and the Krylov methods are supplied.
 *
 * Both solvers share exa_pa_apply AND the same Jacobi preconditioner, so the
 * measured difference is the Krylov method's own cost -- vectors kept and
 * orthogonalized -- and nothing else.
 *
 * THE PRECONDITIONER IS ExaConstit's. exa_pa_diagonal is a transcription of
 * AssembleGradDiagonalPA (mechanics_integrators.cpp:671-793), which is exactly
 * what feeds MechOperatorJacobiSmoother (mechanics_operator.cpp:53). An earlier
 * version of this benchmark ran both solvers UNPRECONDITIONED and reported a
 * much larger speedup; that was the single biggest thing making the comparison
 * unrepresentative, since an unpreconditioned ill-conditioned system is
 * maximally unkind to restarted GMRES.
 *
 * ExaConstit's own default is BoomerAMG, not Jacobi (option_parser_v2.hpp:597),
 * so this is still a weaker preconditioner than the default -- but it is one
 * ExaConstit actually implements and offers, rather than one invented here.
 *
 * Jacobi is SPD, so it is a legitimate CG preconditioner; GMRES uses the same
 * operator on the left. Neither solver gets an advantage the other does not.
 *
 * Each solver calls exa_pa_transform_4d + exa_pa_assemble_d first, which is
 * ExaConstit's AssembleGradPA -- the per-Newton-step setup. That is where the
 * tangent enters, and it is why C is an operand of the solve rather than the
 * operator being handed over pre-built: C is what the guard tests.
 */

#include "exaconstit_solve.h"
#include "exaconstit_pa.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* z = M^{-1} r, M = diag(A). */
static void precond(const double *restrict Minv, const double *restrict r,
                    double *restrict z, long n) {
    for (long i = 0; i < n; ++i) z[i] = Minv[i] * r[i];
}

static double dot(const double *a, const double *b, long n) {
    double s = 0.0;
    for (long i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
static double nrm(const double *a, long n) { return sqrt(dot(a, a, n)); }

/* AssembleGradPA + AssembleGradDiagonalPA: build D and the Jacobi diagonal from
 * the tangent. Per Newton step, not per iteration -- which is also the level at
 * which the guard's check would run in a real integration. Minv holds 1/diag. */
static long prepare(const double *C, void *pav, double **Minv_out) {
    exa_pa *p = (exa_pa *)pav;
    exa_pa_transform_4d(p, C);
    exa_pa_assemble_d(p);
    double *d = malloc((size_t)p->ndof * sizeof(double));
    exa_pa_diagonal(p, C, d);
    for (long i = 0; i < p->ndof; ++i) d[i] = 1.0 / d[i];
    *Minv_out = d;
    return p->ndof;
}

/* ------------------------------------------------------------------------- */
/* CG -- the specialized arm. Requires a symmetric positive definite operator. */
/* ------------------------------------------------------------------------- */
double exa_solve_cg(const double *restrict C, const double *restrict b,
                    double *restrict x, void *pa, long maxit, double tol) {
    double *Minv = NULL;
    const long ndof = prepare(C, pa, &Minv);
    double *r = malloc((size_t)ndof * sizeof(double));
    double *z = malloc((size_t)ndof * sizeof(double));
    double *p = malloc((size_t)ndof * sizeof(double));
    double *Ap = malloc((size_t)ndof * sizeof(double));

    memset(x, 0, (size_t)ndof * sizeof(double));
    memcpy(r, b, (size_t)ndof * sizeof(double));      /* x = 0 so r = b */
    precond(Minv, r, z, ndof);
    memcpy(p, z, (size_t)ndof * sizeof(double));

    const double bnorm = nrm(b, ndof);
    const double target = tol * (bnorm > 0.0 ? bnorm : 1.0);
    double rz = dot(r, z, ndof);
    double rn = bnorm;

    long it = 0;
    for (; it < maxit; ++it) {
        if (rn <= target) break;
        exa_pa_apply((exa_pa *)pa, p, Ap);
        const double pAp = dot(p, Ap, ndof);
        if (!(fabs(pAp) > 0.0)) break;
        const double alpha = rz / pAp;
        for (long i = 0; i < ndof; ++i) { x[i] += alpha * p[i]; r[i] -= alpha * Ap[i]; }
        rn = nrm(r, ndof);
        if (!isfinite(rn)) { it = maxit; break; }
        if (rn <= target) { ++it; break; }
        precond(Minv, r, z, ndof);
        const double rz_new = dot(r, z, ndof);
        const double beta = rz_new / rz;
        for (long i = 0; i < ndof; ++i) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }

    const int converged = (rn <= target) && isfinite(rn);
    free(r); free(z); free(p); free(Ap); free(Minv);
    return converged ? (double)it : -(double)it;
}

/* ------------------------------------------------------------------------- */
/* GMRES(m) -- the general arm, correct for any nonsingular operator.          */
/* ------------------------------------------------------------------------- */
double exa_solve(const double *restrict C, const double *restrict b,
                 double *restrict x, void *pa, long maxit, double tol) {
    double *Minv = NULL;
    const long ndof = prepare(C, pa, &Minv);
    const int m = EXA_GMRES_M;

    double *rr = malloc((size_t)ndof * sizeof(double));
    double *V = malloc((size_t)(m + 1) * (size_t)ndof * sizeof(double));
    double *w = malloc((size_t)ndof * sizeof(double));
    double *H = calloc((size_t)(m + 1) * (size_t)m, sizeof(double));
    double *cs = calloc((size_t)m, sizeof(double));
    double *sn = calloc((size_t)m, sizeof(double));
    double *g = calloc((size_t)(m + 1), sizeof(double));
    double *y = calloc((size_t)m, sizeof(double));

    memset(x, 0, (size_t)ndof * sizeof(double));
    const double bnorm = nrm(b, ndof);
    const double target = tol * (bnorm > 0.0 ? bnorm : 1.0);

    long applies = 0;
    double resid = bnorm;   /* TRUE residual, checked at each restart */

    while (applies < maxit && resid > target) {
        /* Left preconditioning: iterate on M^{-1}A x = M^{-1}b. The true
         * residual is what gates the outer loop, so the stopping criterion is
         * the same quantity CG uses and the two are directly comparable. */
        exa_pa_apply((exa_pa *)pa, x, w); applies++;
        for (long i = 0; i < ndof; ++i) rr[i] = b[i] - w[i];
        resid = nrm(rr, ndof);
        if (resid <= target) break;
        precond(Minv, rr, V, ndof);
        double beta = nrm(V, ndof);
        if (!(beta > 0.0) || !isfinite(beta)) break;
        for (long i = 0; i < ndof; ++i) V[i] /= beta;
        memset(g, 0, (size_t)(m + 1) * sizeof(double));
        g[0] = beta;

        int k = 0;
        for (int j = 0; j < m && applies < maxit; ++j) {
            exa_pa_apply((exa_pa *)pa, V + (size_t)j * ndof, rr); applies++;
            precond(Minv, rr, w, ndof);
            for (int i = 0; i <= j; ++i) {                        /* MGS */
                const double h = dot(w, V + (size_t)i * ndof, ndof);
                H[i * m + j] = h;
                for (long t = 0; t < ndof; ++t) w[t] -= h * V[(size_t)i * ndof + t];
            }
            const double hnext = nrm(w, ndof);
            H[(j + 1) * m + j] = hnext;
            if (hnext > 0.0)
                for (long t = 0; t < ndof; ++t) V[(size_t)(j + 1) * ndof + t] = w[t] / hnext;

            for (int i = 0; i < j; ++i) {
                const double t0 = cs[i] * H[i * m + j] + sn[i] * H[(i + 1) * m + j];
                H[(i + 1) * m + j] = -sn[i] * H[i * m + j] + cs[i] * H[(i + 1) * m + j];
                H[i * m + j] = t0;
            }
            const double d = hypot(H[j * m + j], H[(j + 1) * m + j]);
            if (!(d > 0.0)) { k = j; break; }
            cs[j] = H[j * m + j] / d;
            sn[j] = H[(j + 1) * m + j] / d;
            H[j * m + j] = d;
            H[(j + 1) * m + j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] = cs[j] * g[j];
            /* Preconditioned residual estimate, used only to break the inner
             * cycle early. The outer loop re-checks the TRUE residual. */
            k = j + 1;
            if (fabs(g[j + 1]) <= tol * beta) break;
        }

        for (int i = k - 1; i >= 0; --i) {
            double s = g[i];
            for (int j2 = i + 1; j2 < k; ++j2) s -= H[i * m + j2] * y[j2];
            y[i] = (H[i * m + i] != 0.0) ? s / H[i * m + i] : 0.0;
        }
        for (int i = 0; i < k; ++i)
            for (long t = 0; t < ndof; ++t) x[t] += y[i] * V[(size_t)i * ndof + t];
    }

    const int converged = (resid <= target) && isfinite(resid);
    free(rr); free(V); free(w); free(H); free(cs); free(sn); free(g); free(y); free(Minv);
    return converged ? (double)applies : -(double)applies;
}
