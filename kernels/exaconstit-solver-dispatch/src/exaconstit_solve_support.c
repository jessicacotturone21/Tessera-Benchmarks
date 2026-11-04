/* Dataset, timing and reporting for the solver-dispatch benchmark over
 * ExaConstit's partial-assembly operator.
 *
 * Identical across arms: compiled once and linked into both the rewritten and
 * the base binary, so nothing here can produce a measured difference.
 */

#define _POSIX_C_SOURCE 200809L

#include "exaconstit_solve.h"
#include "exaconstit_pa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

typedef struct {
    long n, maxit, reps, ndof;
    int sym;
    double tol;
    exa_pa *pa;
    double *C;   /* 36, the predicate's operand */
    double *b;
    double *x;
} exa_solve_ds;

static unsigned long rng;
static double nextv(void) {
    rng = rng * 6364136223846793005UL + 1442695040888963407UL;
    return (double)((rng >> 43) % 2000001UL) / 1000000.0 - 1.0;
}

/* The 6x6 Voigt tangent, stored COLUMN-MAJOR to match the quadrature function
 * ExaConstit reads (perm3{2,1,0} on {6,6,npts}; ExaCMech writes row major and
 * kernel_postprocessing transposes it, mechanics_ecmech.cpp:180-191).
 *
 * sym = 1: symmetric with a dominant positive diagonal, so the assembled
 *          operator is SPD -- an elastic step, or associative flow.
 * sym = 0: each off-diagonal pair independently perturbed ~30%, modelling the
 *          non-symmetric consistent tangent of non-associative crystal
 *          plasticity.
 *
 * Note a symmetric matrix is identical row- or column-major, so the storage
 * convention only matters for the sym = 0 case -- where it decides which
 * triangle is perturbed, not whether the guard fires.
 */
static void fill_c(double *C, int sym) {
    for (int p = 0; p < 6; ++p)
        for (int q = p; q < 6; ++q) {
            const double v = 0.4 * nextv();
            C[q * 6 + p] = v;
            C[p * 6 + q] = v;
        }
    for (int p = 0; p < 6; ++p) C[p * 6 + p] = 3.0 + fabs(nextv());
    if (!sym)
        for (int p = 0; p < 6; ++p)
            for (int q = p + 1; q < 6; ++q)
                C[q * 6 + p] = C[p * 6 + q] * (1.0 + 0.3 * nextv());
}

void *exa_solve_setup(int argc, char **argv) {
    long n = 8, maxit = 20000, reps = 1;
    int sym = 1, verify = 0, pos = 0;
    double tol = 1.0e-8;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) { verify = 1; continue; }
        const long v = atol(argv[i]);
        if (pos == 0) n = v;
        else if (pos == 1) sym = (int)v;
        else if (pos == 2) reps = v;
        pos++;
    }

    exa_solve_ds *ds = calloc(1, sizeof(exa_solve_ds));
    ds->n = n;
    ds->maxit = maxit;
    ds->reps = reps > 0 ? reps : 1;
    ds->sym = sym ? 1 : 0;
    ds->tol = tol;
    ds->pa = exa_pa_create(n, n, n);        /* n x n x n hex8 elements */
    ds->ndof = ds->pa->ndof;
    ds->C = calloc(36, sizeof(double));
    ds->b = calloc((size_t)ds->ndof, sizeof(double));
    ds->x = calloc((size_t)ds->ndof, sizeof(double));

    rng = 0x9E3779B97F4A7C15UL;
    fill_c(ds->C, ds->sym);
    for (long i = 0; i < ds->ndof; ++i) ds->b[i] = nextv();

    if (verify) {
        double *xg = calloc((size_t)ds->ndof, sizeof(double));
        double *xc = calloc((size_t)ds->ndof, sizeof(double));
        double *r = calloc((size_t)ds->ndof, sizeof(double));

        double casym = 0.0, cscale = 0.0;
        for (int p = 0; p < 6; ++p)
            for (int q = 0; q < 6; ++q) {
                const double d = fabs(ds->C[p * 6 + q] - ds->C[q * 6 + p]);
                if (d > casym) casym = d;
                if (fabs(ds->C[p * 6 + q]) > cscale) cscale = fabs(ds->C[p * 6 + q]);
            }

        exa_pa_transform_4d(ds->pa, ds->C);
        exa_pa_assemble_d(ds->pa);
        const double oasym = exa_pa_check_symmetry(ds->pa, 5);

        const double ig = exa_solve(ds->C, ds->b, xg, ds->pa, maxit, tol);
        const double ic = exa_solve_cg(ds->C, ds->b, xc, ds->pa, maxit, tol);

        /* True relative residuals, computed independently of the solvers. */
        exa_pa_transform_4d(ds->pa, ds->C);
        exa_pa_assemble_d(ds->pa);
        double bn = 0.0;
        for (long i = 0; i < ds->ndof; ++i) bn += ds->b[i] * ds->b[i];
        bn = sqrt(bn);
        double rg = 0.0, rc = 0.0;
        exa_pa_apply(ds->pa, xg, r);
        for (long i = 0; i < ds->ndof; ++i) { const double e = ds->b[i]-r[i]; rg += e*e; }
        exa_pa_apply(ds->pa, xc, r);
        for (long i = 0; i < ds->ndof; ++i) { const double e = ds->b[i]-r[i]; rc += e*e; }

        printf("verify elems=%ldx%ldx%ld ndof=%ld sym=%d tol=%.1e\n",
               n, n, n, ds->ndof, ds->sym, tol);
        printf("  cmat asymmetry (rel)     = %.3e\n", casym / cscale);
        printf("  OPERATOR asymmetry (rel) = %.3e%s\n", oasym,
               ds->sym ? "   (must be round-off: A symmetric <=> cmat symmetric)"
                       : "   (A inherits the tangent's asymmetry)");
        printf("  gmres applies=%+.0f  true_rel_resid=%.3e\n", ig, sqrt(rg)/bn);
        /* CG's failure on a non-symmetric operator is SIZE-DEPENDENT, so this
         * does not assert it: the short recurrence has no convergence theory
         * without symmetry, but it can survive when the system is small and
         * well conditioned. Do not read a converging CG as evidence the guard
         * is unnecessary. */
        printf("  cg    applies=%+.0f  true_rel_resid=%.3e%s\n", ic, sqrt(rc)/bn,
               ds->sym ? "   (both must converge)"
                       : "   (CG unsupported here; may converge anyway at small n)");
        printf("  NOTE a negative applies count means the solver hit maxit.\n");
        free(xg); free(xc); free(r);
        exit(0);
    }
    return ds;
}

long    exa_solve_maxit(void *p) { return ((exa_solve_ds *)p)->maxit; }
long    exa_solve_reps(void *p)  { return ((exa_solve_ds *)p)->reps; }
double  exa_solve_tol(void *p)   { return ((exa_solve_ds *)p)->tol; }
void   *exa_solve_pa_ptr(void *p){ return (void *)((exa_solve_ds *)p)->pa; }
double *exa_solve_c_ptr(void *p) { return ((exa_solve_ds *)p)->C; }
double *exa_solve_b_ptr(void *p) { return ((exa_solve_ds *)p)->b; }
double *exa_solve_x_ptr(void *p) { return ((exa_solve_ds *)p)->x; }

double exa_solve_now(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + 1.0e-6 * (double)tv.tv_usec;
}

void exa_solve_report(void *p, double elapsed, double iters) {
    exa_solve_ds *ds = (exa_solve_ds *)p;
    const char *arm = getenv("EXA_ARM");
    if (arm == NULL) arm = "unknown";

    double chk = 0.0;
    for (long i = 0; i < ds->ndof; ++i) chk += ds->x[i] * (double)(1 + (i & 15));

    printf("arm=%s elems=%ldx%ldx%ld ndof=%ld sym=%d gmres_m=%d tol=%.1e reps=%ld "
           "elapsed_seconds=%.6f applies=%+.0f ms_per_solve=%.3f checksum=%.12e\n",
           arm, ds->n, ds->n, ds->n, ds->ndof, ds->sym, EXA_GMRES_M, ds->tol,
           ds->reps, elapsed, iters, elapsed * 1.0e3 / (double)ds->reps, chk);
}
