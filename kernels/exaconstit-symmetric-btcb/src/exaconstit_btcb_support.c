/* Dataset, timing and reporting for the ExaConstit B^T C B benchmark.
 *
 * Everything the hand-written MLIR fixture cannot express conveniently lives
 * here, so exaconstit_btcb_bench.mlir stays short enough to read at a glance.
 * The fixture calls these as plain llvm.func declarations.
 *
 * THIS TU IS IDENTICAL ACROSS ARMS. It is compiled once and linked into both
 * the rewritten and the base binary, so nothing here can contribute to a
 * measured difference.
 *
 * WHY exa_perturb EXISTS
 *
 * It mirrors `tan_stiff *= ip.weight * Ttr.Weight()` at ExaConstit
 * src/fem_operators/mechanics_integrators.cpp:143 -- exactly 36 multiplies,
 * the same work the real code does before the two GEMMs. Scaling by a single
 * factor preserves symmetry exactly (the same multiply lands on C[p][q] and
 * C[q][p]), so it cannot turn a symmetric tangent asymmetric or vice versa.
 * It also sits in this TU, which keeps the optimizer from treating the per-site
 * tangent as loop-invariant.
 */

#define _POSIX_C_SOURCE 200809L

#include "exaconstit_btcb.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

/* Default K footprint used to pick nsites when the caller does not. 150 MB is
 * comfortably out of last-level cache, which matters: a hot 24x24 resident in
 * L1 would flatter the rewrite by hiding the memory traffic that real assembly
 * pays. */
#define EXA_DEFAULT_K_BYTES (150.0 * 1024.0 * 1024.0)

typedef struct {
    long nsites;
    long dof;
    long n;      /* 3 * dof */
    int  sym;    /* 1 = symmetric tangent, 0 = asymmetric */
    double *Bt;  /* nsites * n * 6 */
    double *C;   /* nsites * 36    */
    double *K;   /* nsites * n * n */
} exa_dataset;

/* ------------------------------------------------------------------------- */
/* Allocation                                                                 */
/* ------------------------------------------------------------------------- */

/* 64-byte aligned so the kernels' and the guard's vector loads are aligned.
 * The guard in particular folds into <8 x double> / <4 x double> compares. */
static double *exa_alloc(size_t count) {
    void *p = NULL;
    if (posix_memalign(&p, 64, count * sizeof(double)) != 0 || p == NULL) {
        fprintf(stderr, "exaconstit_btcb: out of memory (%zu doubles)\n", count);
        exit(1);
    }
    memset(p, 0, count * sizeof(double));
    return (double *)p;
}

/* Deterministic, portable, and not rand(): the two arms must see byte-identical
 * inputs, and we do not want libc version differences in the way. */
static unsigned long exa_rng_state;
static double exa_next(void) {
    exa_rng_state = exa_rng_state * 6364136223846793005UL + 1442695040888963407UL;
    /* top 21 bits -> roughly [-1, 1) */
    return (double)((exa_rng_state >> 43) % 2000001UL) / 1000000.0 - 1.0;
}

/* B^T for one site: zeros everywhere except the three nonzero columns of each
 * dof block. The zeros are REAL STORED ZEROS -- exa_btcb_dense reads them, the
 * way MFEM does, so dense and sparse compute the same thing. */
static void exa_fill_bt(double *Bt, long n, long dof) {
    memset(Bt, 0, (size_t)n * EXA_VOIGT * sizeof(double));
    for (long r = 0; r < n; ++r) {
        const int *c = exa_bt_cols[r / dof];
        for (int k = 0; k < 3; ++k) {
            Bt[r * EXA_VOIGT + c[k]] = exa_next();
        }
    }
}

/* The material tangent for one site.
 *
 * sym = 1: symmetric, as ExaCMech returns on an elastic step or under
 *          associative flow.
 * sym = 0: every off-diagonal pair given an independent ~10% relative
 *          perturbation, modelling the modestly non-symmetric consistent
 *          tangent of non-associative crystal plasticity.
 *
 * THE MAGNITUDE MATTERS, AND AN EARLIER VERSION GOT IT WRONG. Nudging a single
 * entry by one ulp does make the guard take the else branch -- but it also makes
 * exa_btcb_sym very nearly RIGHT, so the "guard is load-bearing" check came back
 * at 2e-16 and proved nothing. A perturbation the size of the real physical
 * asymmetry gives an O(1e-1) disagreement, which is what the check is for.
 *
 * There is no cost argument for a small perturbation either. It would be
 * tempting to perturb only the pair `symmetric` compares last (C[4][5], i.e.
 * comparison 15 of 15, since symmetryOf walks r = 0..5, c = r+1..5) to force a
 * worst case. That is meaningless: tessera-lower-guards emits a BITWISE
 * and-chain rather than short-circuiting branches
 * (LowerTesseraGuards.cpp:212-219), and clang folds it into two vector compares
 * plus a reduction and a SINGLE branch. All 15 pairs are always compared
 * whichever one differs, so the guard's cost is data-independent. */
static void exa_fill_c(double *C, int sym) {
    for (int p = 0; p < EXA_VOIGT; ++p) {
        for (int q = p; q < EXA_VOIGT; ++q) {
            double v = exa_next();
            C[p * EXA_VOIGT + q] = v;
            C[q * EXA_VOIGT + p] = v;
        }
    }
    if (!sym) {
        for (int p = 0; p < EXA_VOIGT; ++p) {
            for (int q = p + 1; q < EXA_VOIGT; ++q) {
                C[q * EXA_VOIGT + p] =
                    C[p * EXA_VOIGT + q] * (1.0 + 0.1 * exa_next());
            }
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Verification (never timed)                                                 */
/* ------------------------------------------------------------------------- */

static double exa_maxabs(const double *a, long m) {
    double d = 0.0;
    for (long i = 0; i < m; ++i) {
        if (fabs(a[i]) > d) d = fabs(a[i]);
    }
    return d;
}

static double exa_maxdiff(const double *a, const double *b, long m) {
    double d = 0.0;
    for (long i = 0; i < m; ++i) {
        double x = fabs(a[i] - b[i]);
        if (x > d) d = x;
    }
    return d;
}

/* Runs all three kernels over the same inputs into separate K buffers and
 * prints the disagreements. Expected:
 *
 *   sym=1  dense-vs-sparse ~1e-16;  sparse-vs-sym ~1e-16
 *   sym=0  dense-vs-sparse ~1e-16;  sparse-vs-sym ~1e-02..1e-01  <- MUST be large
 *
 * That last row is the point: it is what makes the guard load-bearing rather
 * than decorative. Note that comparing traces would NOT show it -- exa_btcb_sym
 * computes the diagonal identically, so all three return the same trace even
 * when their off-diagonals disagree by O(1). See exaconstit_btcb.h. */
static void exa_verify(const exa_dataset *ds) {
    const long n = ds->n, m = n * n;
    double *K1 = exa_alloc((size_t)m);
    double *K2 = exa_alloc((size_t)m);
    double *K3 = exa_alloc((size_t)m);

    const double *Bt = ds->Bt;
    const double *C = ds->C;

    double t1 = exa_btcb_dense(Bt, C, K1, n);
    double t2 = exa_btcb(Bt, C, K2, n);
    double t3 = exa_btcb_sym(Bt, C, K3, n);

    const double scale = exa_maxabs(K1, m);
    printf("verify dof=%ld n=%ld sym=%d\n", ds->dof, n, ds->sym);
    printf("  dense_vs_sparse_rel = %.3e\n", exa_maxdiff(K1, K2, m) / scale);
    printf("  sparse_vs_sym_rel   = %.3e%s\n", exa_maxdiff(K2, K3, m) / scale,
           ds->sym ? "   (expect ~1e-16: round-off only)"
                   : "   (expect ~1e-02..1e-01, i.e. >=14 orders above round-off:"
                     " guard is load-bearing)");
    printf("  traces              = %.12e %.12e %.12e   (identical by construction;"
           " NOT a correctness signal)\n", t1, t2, t3);

    free(K1);
    free(K2);
    free(K3);
}

/* ------------------------------------------------------------------------- */
/* Entry points called from the MLIR fixture                                  */
/* ------------------------------------------------------------------------- */

/* argv: [nsites] [dof] [sym], plus an optional --verify anywhere.
 * nsites = 0 (or absent) derives a count giving ~150 MB of K. */
void *exa_setup(int argc, char **argv) {
    long nsites = 0, dof = 8;
    int sym = 1, verify = 0, positional = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) {
            verify = 1;
            continue;
        }
        long v = atol(argv[i]);
        if (positional == 0) nsites = v;
        else if (positional == 1) dof = v;
        else if (positional == 2) sym = (int)v;
        positional++;
    }

    if (dof < 1 || 3 * dof > EXA_MAX_N) {
        fprintf(stderr, "exaconstit_btcb: dof must be in [1, %d]\n", EXA_MAX_N / 3);
        exit(1);
    }

    exa_dataset *ds = (exa_dataset *)calloc(1, sizeof(exa_dataset));
    ds->dof = dof;
    ds->n = 3 * dof;
    ds->sym = sym ? 1 : 0;

    if (nsites <= 0) {
        nsites = (long)(EXA_DEFAULT_K_BYTES /
                        ((double)ds->n * (double)ds->n * (double)sizeof(double)));
        if (nsites < 1) nsites = 1;
    }
    ds->nsites = nsites;

    ds->Bt = exa_alloc((size_t)nsites * (size_t)ds->n * EXA_VOIGT);
    ds->C = exa_alloc((size_t)nsites * EXA_VOIGT * EXA_VOIGT);
    ds->K = exa_alloc((size_t)nsites * (size_t)ds->n * (size_t)ds->n);

    exa_rng_state = 0x9E3779B97F4A7C15UL;
    for (long i = 0; i < nsites; ++i) {
        exa_fill_bt(ds->Bt + i * ds->n * EXA_VOIGT, ds->n, dof);
        exa_fill_c(ds->C + i * EXA_VOIGT * EXA_VOIGT, ds->sym);
    }

    if (verify) {
        exa_verify(ds);
        exit(0);
    }
    return ds;
}

long exa_num_sites(void *p) { return ((exa_dataset *)p)->nsites; }

/* n = 3*dof, which is what the kernels take. Deliberately NOT named exa_dof:
 * the tessera.call's fourth operand is n, and a mismatch there would be a
 * 3x silent size error. */
long exa_n(void *p) { return ((exa_dataset *)p)->n; }

double *exa_bt_ptr(void *p, long i) {
    exa_dataset *ds = (exa_dataset *)p;
    return ds->Bt + i * ds->n * EXA_VOIGT;
}

double *exa_c_ptr(void *p, long i) {
    exa_dataset *ds = (exa_dataset *)p;
    return ds->C + i * EXA_VOIGT * EXA_VOIGT;
}

double *exa_k_ptr(void *p, long i) {
    exa_dataset *ds = (exa_dataset *)p;
    return ds->K + i * ds->n * ds->n;
}

/* See the header comment on why this exists. 36 multiplies, symmetry-preserving. */
void exa_perturb(void *p, long i) {
    exa_dataset *ds = (exa_dataset *)p;
    double *C = ds->C + i * EXA_VOIGT * EXA_VOIGT;
    const double s = 1.0 + 1.0e-15 * (double)(i & 7);
    for (int k = 0; k < EXA_VOIGT * EXA_VOIGT; ++k) {
        C[k] *= s;
    }
}

double exa_now_seconds(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + 1.0e-6 * (double)tv.tv_usec;
}

/* `running` is the sum of the kernels' trace returns over the sweep -- a cheap
 * O(n) signal that the loop ran. The full-K checksum below is computed OUTSIDE
 * the timed region and is the one that would actually catch a guard that took
 * the wrong branch, because it sees off-diagonal entries. */
void exa_report(void *p, double elapsed, long iters, double running) {
    exa_dataset *ds = (exa_dataset *)p;
    const char *arm = getenv("EXA_ARM");
    if (arm == NULL) arm = "unknown";

    double full = 0.0;
    const long per = ds->n * ds->n;
    for (long i = 0; i < ds->nsites; ++i) {
        const double *K = ds->K + i * per;
        for (long j = 0; j < per; ++j) {
            full += K[j] * (double)(1 + (j & 15));
        }
    }

    const double k_mb = (double)ds->nsites * (double)per * (double)sizeof(double)
                        / (1024.0 * 1024.0);

    printf("arm=%s dof=%ld n=%ld sites=%ld sym=%d k_mb=%.1f "
           "elapsed_seconds=%.6f iterations=%ld ns_per_op=%.1f "
           "running=%.12e full_checksum=%.12e\n",
           arm, ds->dof, ds->n, ds->nsites, ds->sym, k_mb,
           elapsed, iters, elapsed * 1.0e9 / (double)iters, running, full);
}
