/* See exaconstit_pa.h. The three marked kernels are transcriptions of
 * ExaConstit source; keep them that way. */

#include "exaconstit_pa.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* --- RAJA layout reproductions ------------------------------------------- */
/* Gt: perm3{2,1,0} on {nnodes, dim, nqpts} */
#define GT(p, i, j, q) ((p)->grad[(q) * EXA_NNODES * EXA_DIM + (j) * EXA_NNODES + (i)])
/* J: perm4{3,2,1,0} on {dim, dim, nqpts, nelems} */
#define JAC(p, l, k, q, e) \
    ((p)->jacobian[(e) * EXA_DIM * EXA_DIM * EXA_NQPTS + (q) * EXA_DIM * EXA_DIM + (k) * EXA_DIM + (l)])
/* pa_mat: perm6{5,4,3,2,1,0} on {dim,dim,dim,dim,nqpts,nelems} */
#define C4D(p, a, b, c, d, q, e) \
    ((p)->pa_mat[(e) * 81 * EXA_NQPTS + (q) * 81 + (d) * 27 + (c) * 9 + (b) * 3 + (a)])
/* pa_dmat: RAJA::Layout<DIM6> with NO permutation -> row-major */
#define DM(p, e, q, a, b, c, d) \
    ((p)->pa_dmat[((((((e) * EXA_NQPTS + (q)) * 3 + (a)) * 3 + (b)) * 3 + (c)) * 3 + (d))])
/* E-vectors: perm3{2,1,0} on {nnodes, dim, nelems} */
#define EV(v, i, k, e) ((v)[(e) * EXA_NNODES * EXA_DIM + (k) * EXA_NNODES + (i)])

/* --- mesh, shape derivatives, jacobians ---------------------------------- */

static const int kCorner[8][3] = {
    {0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}
};

exa_pa *exa_pa_create(long nx, long ny, long nz) {
    exa_pa *p = calloc(1, sizeof(exa_pa));
    p->nx = nx; p->ny = ny; p->nz = nz;
    p->nelems = nx * ny * nz;
    const long gx = nx + 1, gy = ny + 1, gz = nz + 1;
    p->nnodes_g = gx * gy * gz;
    p->ndof = 3 * p->nnodes_g;

    /* Connectivity: structured grid, MFEM hex8 corner ordering. */
    p->conn = malloc((size_t)p->nelems * 8 * sizeof(int));
    for (long ez = 0; ez < nz; ++ez)
        for (long ey = 0; ey < ny; ++ey)
            for (long ex = 0; ex < nx; ++ex) {
                const long e = (ez * ny + ey) * nx + ex;
                for (int a = 0; a < 8; ++a) {
                    const long gxi = ex + kCorner[a][0];
                    const long gyi = ey + kCorner[a][1];
                    const long gzi = ez + kCorner[a][2];
                    p->conn[e * 8 + a] = (int)((gzi * gy + gyi) * gx + gxi);
                }
            }

    /* Fixed-dof mask: the z = 0 face. */
    p->fixed = calloc((size_t)p->ndof, sizeof(int));
    for (long gyi = 0; gyi < gy; ++gyi)
        for (long gxi = 0; gxi < gx; ++gxi) {
            const long node = (0 * gy + gyi) * gx + gxi;   /* gzi == 0 */
            for (int c = 0; c < EXA_DIM; ++c) p->fixed[node * 3 + c] = 1;
        }

    /* 2x2x2 Gauss on [0,1]^3, matching MFEM's reference hex. */
    const double g0 = 0.5 - 0.5 / sqrt(3.0), g1 = 0.5 + 0.5 / sqrt(3.0);
    const double gp[2] = {g0, g1};
    p->W = malloc(EXA_NQPTS * sizeof(double));
    p->grad = malloc((size_t)EXA_NQPTS * EXA_DIM * EXA_NNODES * sizeof(double));
    int q = 0;
    for (int kz = 0; kz < 2; ++kz)
        for (int ky = 0; ky < 2; ++ky)
            for (int kx = 0; kx < 2; ++kx, ++q) {
                const double xi[3] = {gp[kx], gp[ky], gp[kz]};
                p->W[q] = 0.125;              /* (0.5)^3 */
                for (int a = 0; a < 8; ++a) {
                    double f[3], df[3];
                    for (int d = 0; d < 3; ++d) {
                        f[d] = kCorner[a][d] ? xi[d] : 1.0 - xi[d];
                        df[d] = kCorner[a][d] ? 1.0 : -1.0;
                    }
                    GT(p, a, 0, q) = df[0] * f[1] * f[2];
                    GT(p, a, 1, q) = f[0] * df[1] * f[2];
                    GT(p, a, 2, q) = f[0] * f[1] * df[2];
                }
            }

    /* Uniform grid: J = diag(hx, hy, hz) at every point of every element. */
    p->jacobian = calloc((size_t)EXA_DIM * EXA_DIM * EXA_NQPTS * p->nelems, sizeof(double));
    const double h[3] = {1.0 / (double)nx, 1.0 / (double)ny, 1.0 / (double)nz};
    for (long e = 0; e < p->nelems; ++e)
        for (int qq = 0; qq < EXA_NQPTS; ++qq)
            for (int d = 0; d < EXA_DIM; ++d) JAC(p, d, d, qq, e) = h[d];

    p->pa_mat = calloc((size_t)81 * EXA_NQPTS * p->nelems, sizeof(double));
    p->pa_dmat = calloc((size_t)81 * EXA_NQPTS * p->nelems, sizeof(double));
    p->xe = calloc((size_t)EXA_NNODES * EXA_DIM * p->nelems, sizeof(double));
    p->ye = calloc((size_t)EXA_NNODES * EXA_DIM * p->nelems, sizeof(double));
    return p;
}

void exa_pa_destroy(exa_pa *p) {
    if (!p) return;
    free(p->conn); free(p->fixed); free(p->grad); free(p->jacobian); free(p->W);
    free(p->pa_mat); free(p->pa_dmat); free(p->xe); free(p->ye);
    free(p);
}

/* --- TransformMatGradTo4D (assembly_ops.hpp:489-579) ---------------------- */
/* cmat(r,c) is COLUMN-MAJOR in the quadrature function: perm3{2,1,0} on
 * {6,6,npts} gives cmat(r,c,i) = data[i*36 + c*6 + r]. ExaCMech writes row
 * major and kernel_postprocessing transposes it (mechanics_ecmech.cpp:180-191),
 * which is what makes the stored form column major. */
#define CM(cmat, r, c) ((cmat)[(c) * 6 + (r)])

void exa_pa_transform_4d(exa_pa *p, const double *cmat) {
    for (long e = 0; e < p->nelems; ++e)
        for (int i = 0; i < EXA_NQPTS; ++i) {
            /* Column 0 */
            C4D(p,0,0,0,0,i,e) = CM(cmat,0,0);  C4D(p,1,1,0,0,i,e) = CM(cmat,1,0);
            C4D(p,2,2,0,0,i,e) = CM(cmat,2,0);  C4D(p,1,2,0,0,i,e) = CM(cmat,3,0);
            C4D(p,2,1,0,0,i,e) = C4D(p,1,2,0,0,i,e);
            C4D(p,2,0,0,0,i,e) = CM(cmat,4,0);  C4D(p,0,2,0,0,i,e) = C4D(p,2,0,0,0,i,e);
            C4D(p,0,1,0,0,i,e) = CM(cmat,5,0);  C4D(p,1,0,0,0,i,e) = C4D(p,0,1,0,0,i,e);
            /* Column 1 */
            C4D(p,0,0,1,1,i,e) = CM(cmat,0,1);  C4D(p,1,1,1,1,i,e) = CM(cmat,1,1);
            C4D(p,2,2,1,1,i,e) = CM(cmat,2,1);  C4D(p,1,2,1,1,i,e) = CM(cmat,3,1);
            C4D(p,2,1,1,1,i,e) = C4D(p,1,2,1,1,i,e);
            C4D(p,2,0,1,1,i,e) = CM(cmat,4,1);  C4D(p,0,2,1,1,i,e) = C4D(p,2,0,1,1,i,e);
            C4D(p,0,1,1,1,i,e) = CM(cmat,5,1);  C4D(p,1,0,1,1,i,e) = C4D(p,0,1,1,1,i,e);
            /* Column 2 */
            C4D(p,0,0,2,2,i,e) = CM(cmat,0,2);  C4D(p,1,1,2,2,i,e) = CM(cmat,1,2);
            C4D(p,2,2,2,2,i,e) = CM(cmat,2,2);  C4D(p,1,2,2,2,i,e) = CM(cmat,3,2);
            C4D(p,2,1,2,2,i,e) = C4D(p,1,2,2,2,i,e);
            C4D(p,2,0,2,2,i,e) = CM(cmat,4,2);  C4D(p,0,2,2,2,i,e) = C4D(p,2,0,2,2,i,e);
            C4D(p,0,1,2,2,i,e) = CM(cmat,5,2);  C4D(p,1,0,2,2,i,e) = C4D(p,0,1,2,2,i,e);
            /* Column 3 -> (1,2) and its mirror (2,1) */
            C4D(p,0,0,1,2,i,e) = CM(cmat,0,3);  C4D(p,1,1,1,2,i,e) = CM(cmat,1,3);
            C4D(p,2,2,1,2,i,e) = CM(cmat,2,3);  C4D(p,1,2,1,2,i,e) = CM(cmat,3,3);
            C4D(p,2,1,1,2,i,e) = C4D(p,1,2,1,2,i,e);
            C4D(p,2,0,1,2,i,e) = CM(cmat,4,3);  C4D(p,0,2,1,2,i,e) = C4D(p,2,0,1,2,i,e);
            C4D(p,0,1,1,2,i,e) = CM(cmat,5,3);  C4D(p,1,0,1,2,i,e) = C4D(p,0,1,1,2,i,e);

            C4D(p,0,0,2,1,i,e) = CM(cmat,0,3);  C4D(p,1,1,2,1,i,e) = CM(cmat,1,3);
            C4D(p,2,2,2,1,i,e) = CM(cmat,2,3);  C4D(p,1,2,2,1,i,e) = CM(cmat,3,3);
            C4D(p,2,1,2,1,i,e) = C4D(p,1,2,1,2,i,e);
            C4D(p,2,0,2,1,i,e) = CM(cmat,4,3);  C4D(p,0,2,2,1,i,e) = C4D(p,2,0,1,2,i,e);
            C4D(p,0,1,2,1,i,e) = CM(cmat,5,3);  C4D(p,1,0,2,1,i,e) = C4D(p,0,1,1,2,i,e);
            /* Column 4 -> (2,0) and its mirror (0,2) */
            C4D(p,0,0,2,0,i,e) = CM(cmat,0,4);  C4D(p,1,1,2,0,i,e) = CM(cmat,1,4);
            C4D(p,2,2,2,0,i,e) = CM(cmat,2,4);  C4D(p,1,2,2,0,i,e) = CM(cmat,3,4);
            C4D(p,2,1,2,0,i,e) = C4D(p,1,2,2,0,i,e);
            C4D(p,2,0,2,0,i,e) = CM(cmat,4,4);  C4D(p,0,2,2,0,i,e) = C4D(p,2,0,2,0,i,e);
            C4D(p,0,1,2,0,i,e) = CM(cmat,5,4);  C4D(p,1,0,2,0,i,e) = C4D(p,0,1,2,0,i,e);

            C4D(p,0,0,0,2,i,e) = CM(cmat,0,4);  C4D(p,1,1,0,2,i,e) = CM(cmat,1,4);
            C4D(p,2,2,0,2,i,e) = CM(cmat,2,4);  C4D(p,1,2,0,2,i,e) = CM(cmat,3,4);
            C4D(p,2,1,0,2,i,e) = C4D(p,1,2,2,0,i,e);
            C4D(p,2,0,0,2,i,e) = CM(cmat,4,4);  C4D(p,0,2,0,2,i,e) = C4D(p,2,0,2,0,i,e);
            C4D(p,0,1,0,2,i,e) = CM(cmat,5,4);  C4D(p,1,0,0,2,i,e) = C4D(p,0,1,2,0,i,e);
            /* Column 5 -> (0,1) and its mirror (1,0) */
            C4D(p,0,0,0,1,i,e) = CM(cmat,0,5);  C4D(p,1,1,0,1,i,e) = CM(cmat,1,5);
            C4D(p,2,2,0,1,i,e) = CM(cmat,2,5);  C4D(p,1,2,0,1,i,e) = CM(cmat,3,5);
            C4D(p,2,1,0,1,i,e) = C4D(p,1,2,0,1,i,e);
            C4D(p,2,0,0,1,i,e) = CM(cmat,4,5);  C4D(p,0,2,0,1,i,e) = C4D(p,2,0,0,1,i,e);
            C4D(p,0,1,0,1,i,e) = CM(cmat,5,5);  C4D(p,1,0,0,1,i,e) = C4D(p,0,1,0,1,i,e);

            C4D(p,0,0,1,0,i,e) = CM(cmat,0,5);  C4D(p,1,1,1,0,i,e) = CM(cmat,1,5);
            C4D(p,2,2,1,0,i,e) = CM(cmat,2,5);  C4D(p,1,2,1,0,i,e) = CM(cmat,3,5);
            C4D(p,2,1,1,0,i,e) = C4D(p,1,2,0,1,i,e);
            C4D(p,2,0,1,0,i,e) = CM(cmat,4,5);  C4D(p,0,2,1,0,i,e) = C4D(p,2,0,0,1,i,e);
            C4D(p,0,1,1,0,i,e) = CM(cmat,5,5);  C4D(p,1,0,1,0,i,e) = C4D(p,0,1,0,1,i,e);
        }
}

/* --- AssembleGradPA's D loop (mechanics_integrators.cpp:439-544) ---------- */
void exa_pa_assemble_d(exa_pa *p) {
    memset(p->pa_dmat, 0, (size_t)81 * EXA_NQPTS * p->nelems * sizeof(double));
    /* adj is indexed perm2{1,0} on {dim,dim}: A(r,c) = adj[c*3 + r]. */
    for (long e = 0; e < p->nelems; ++e) {
        double adj[9], c_detJ;
#define A(r, c) (adj[(c) * 3 + (r)])
        for (int q = 0; q < EXA_NQPTS; ++q) {
            {
                const double J11 = JAC(p,0,0,q,e), J21 = JAC(p,1,0,q,e), J31 = JAC(p,2,0,q,e);
                const double J12 = JAC(p,0,1,q,e), J22 = JAC(p,1,1,q,e), J32 = JAC(p,2,1,q,e);
                const double J13 = JAC(p,0,2,q,e), J23 = JAC(p,1,2,q,e), J33 = JAC(p,2,2,q,e);
                const double detJ = J11 * (J22*J33 - J32*J23) - J21 * (J12*J33 - J32*J13)
                                  + J31 * (J12*J23 - J22*J13);
                c_detJ = 1.0 / detJ * p->W[q];
                adj[0] = (J22*J33) - (J23*J32);  adj[1] = (J32*J13) - (J12*J33);
                adj[2] = (J12*J23) - (J22*J13);  adj[3] = (J31*J23) - (J21*J33);
                adj[4] = (J11*J33) - (J13*J31);  adj[5] = (J21*J13) - (J11*J23);
                adj[6] = (J21*J32) - (J31*J22);  adj[7] = (J31*J12) - (J11*J32);
                adj[8] = (J11*J22) - (J12*J21);
            }
            for (int n = 0; n < 3; ++n)
                for (int m = 0; m < 3; ++m)
                    for (int l = 0; l < 3; ++l)
                        for (int r = 0; r < 3; ++r)   /* the unrolled 3x3 in source */
                            for (int c = 0; c < 3; ++c)
                                DM(p, e, q, r, c, l, n) +=
                                    (A(0,r) * C4D(p,0,c,l,m,q,e) +
                                     A(1,r) * C4D(p,1,c,l,m,q,e) +
                                     A(2,r) * C4D(p,2,c,l,m,q,e)) * A(m,n);
            for (int n = 0; n < 3; ++n)
                for (int l = 0; l < 3; ++l)
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            DM(p, e, q, l, n, r, c) *= c_detJ;
        }
#undef A
    }
}

/* --- AddMultGradPA (mechanics_integrators.cpp:628-666) -------------------- */
static void exa_pa_apply_e(exa_pa *p) {
    memset(p->ye, 0, (size_t)EXA_NNODES * EXA_DIM * p->nelems * sizeof(double));
    for (long e = 0; e < p->nelems; ++e) {
        for (int q = 0; q < EXA_NQPTS; ++q) {
            double T[9] = {0,0,0,0,0,0,0,0,0};
            for (int i = 0; i < EXA_DIM; ++i)
                for (int j = 0; j < EXA_DIM; ++j)
                    for (int k = 0; k < EXA_NNODES; ++k) {
                        /* Written exactly as the source does it: D * Gt * X,
                         * associating left to right, with Gt*X recomputed for
                         * each of the nine terms. Hoisting Gt*X out would be a
                         * 2x saving on this loop -- it is one of the
                         * optimizations this benchmark exists to discuss, so the
                         * baseline must NOT have it already. */
                        T[0] += DM(p,e,q,0,0,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[1] += DM(p,e,q,1,0,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[2] += DM(p,e,q,2,0,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[3] += DM(p,e,q,0,1,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[4] += DM(p,e,q,1,1,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[5] += DM(p,e,q,2,1,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[6] += DM(p,e,q,0,2,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[7] += DM(p,e,q,1,2,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                        T[8] += DM(p,e,q,2,2,i,j) * GT(p,k,j,q) * EV(p->xe,k,i,e);
                    }
            /* Tview is perm2{1,0} on {dim,dim}: Tview(j,k) = T[k*3 + j]. */
            for (int k = 0; k < EXA_DIM; ++k)
                for (int j = 0; j < EXA_DIM; ++j)
                    for (int i = 0; i < EXA_NNODES; ++i)
                        EV(p->ye, i, k, e) += GT(p, i, j, q) * T[k * 3 + j];
        }
    }
}

/* Essential boundary condition: every dof on the z = 0 face is fixed, which is
 * what ExaConstit does (src/boundary_conditions/) -- a held face with load
 * applied elsewhere.
 *
 * PINNING ONE NODE IS NOT ENOUGH. A 3D elasticity operator has a SIX
 * dimensional rigid-body null space (3 translations + 3 rotations). Fixing a
 * single node removes only the translations, leaving A singular and CG
 * divergent; an earlier version did exactly that and CG blew up to a residual of
 * 2e18 even for a symmetric tangent. A whole face removes all six.
 *
 * THE CONSTRAINT MUST DROP BOTH THE ROW AND THE COLUMN. Writing y[fixed] =
 * x[fixed] alone gives an identity ROW while leaving the columns intact, and the
 * operator is then asymmetric even for a symmetric tangent -- destroying the very
 * property this benchmark measures. Zeroing constrained entries on the way in
 * drops the column; writing them back on the way out drops the row. */
#define EXA_PA_FIXED(p, gd) ((p)->fixed[(gd)])

void exa_pa_apply(exa_pa *p, const double *x, double *y) {
    for (long e = 0; e < p->nelems; ++e)                       /* gather */
        for (int a = 0; a < EXA_NNODES; ++a) {
            const int gn = p->conn[e * 8 + a];
            for (int c = 0; c < EXA_DIM; ++c) {
                const long gd = (long)gn * 3 + c;
                EV(p->xe, a, c, e) = EXA_PA_FIXED(p, gd) ? 0.0 : x[gd];
            }
        }
    exa_pa_apply_e(p);
    memset(y, 0, (size_t)p->ndof * sizeof(double));
    for (long e = 0; e < p->nelems; ++e)                       /* scatter */
        for (int a = 0; a < EXA_NNODES; ++a) {
            const int gn = p->conn[e * 8 + a];
            for (int c = 0; c < EXA_DIM; ++c) {
                const long gd = (long)gn * 3 + c;
                if (!EXA_PA_FIXED(p, gd)) y[gd] += EV(p->ye, a, c, e);
            }
        }
    for (long gd = 0; gd < p->ndof; ++gd) if (p->fixed[gd]) y[gd] = x[gd];
}

/* --- symmetry probe ------------------------------------------------------- */
double exa_pa_check_symmetry(exa_pa *p, int probes) {
    const long n = p->ndof;
    double *u = malloc((size_t)n * sizeof(double));
    double *v = malloc((size_t)n * sizeof(double));
    double *w = malloc((size_t)n * sizeof(double));
    unsigned long s = 12345u;
    double worst = 0.0;
    for (int t = 0; t < probes; ++t) {
        for (long i = 0; i < n; ++i) {
            s = s * 6364136223846793005UL + 1442695040888963407UL;
            u[i] = (double)((s >> 43) % 2000001UL) / 1000000.0 - 1.0;
            s = s * 6364136223846793005UL + 1442695040888963407UL;
            v[i] = (double)((s >> 43) % 2000001UL) / 1000000.0 - 1.0;
        }
        exa_pa_apply(p, v, w);
        double uAv = 0.0; for (long i = 0; i < n; ++i) uAv += u[i] * w[i];
        exa_pa_apply(p, u, w);
        double vAu = 0.0; for (long i = 0; i < n; ++i) vAu += v[i] * w[i];
        const double d = fabs(uAv - vAu) / (fabs(uAv) > 0 ? fabs(uAv) : 1.0);
        if (d > worst) worst = d;
    }
    free(u); free(v); free(w);
    return worst;
}

/* --- AssembleGradDiagonalPA (mechanics_integrators.cpp:671-793) -----------
 *
 * ExaConstit's own PA diagonal, which feeds MechOperatorJacobiSmoother
 * (mechanics_operator.cpp:53). Note it reads the 6x6 Voigt tangent DIRECTLY
 * rather than the 4D tensor: K(r,c,q,e) with perm4{3,2,1,0} on {6,6,nqpts,nelems}
 * is column-major in (r,c), matching CM() above.
 *
 * The hard-coded Voigt index pairs -- (0,0)(0,5)(0,4) for the x component and so
 * on -- are the source's, transcribed rather than re-derived. They encode the
 * same B-matrix sparsity that GenerateGradMatrix lays out.
 */
void exa_pa_diagonal(exa_pa *p, const double *cmat, double *diag) {
    memset(p->ye, 0, (size_t)EXA_NNODES * EXA_DIM * p->nelems * sizeof(double));
    for (long e = 0; e < p->nelems; ++e) {
        double adj[9], c_detJ;
#define A(r, c) (adj[(c) * 3 + (r)])
        for (int q = 0; q < EXA_NQPTS; ++q) {
            {
                const double J11 = JAC(p,0,0,q,e), J21 = JAC(p,1,0,q,e), J31 = JAC(p,2,0,q,e);
                const double J12 = JAC(p,0,1,q,e), J22 = JAC(p,1,1,q,e), J32 = JAC(p,2,1,q,e);
                const double J13 = JAC(p,0,2,q,e), J23 = JAC(p,1,2,q,e), J33 = JAC(p,2,2,q,e);
                const double detJ = J11 * (J22*J33 - J32*J23) - J21 * (J12*J33 - J32*J13)
                                  + J31 * (J12*J23 - J22*J13);
                c_detJ = 1.0 / detJ * p->W[q];
                adj[0] = (J22*J33) - (J23*J32);  adj[1] = (J32*J13) - (J12*J33);
                adj[2] = (J12*J23) - (J22*J13);  adj[3] = (J31*J23) - (J21*J33);
                adj[4] = (J11*J33) - (J13*J31);  adj[5] = (J21*J13) - (J11*J23);
                adj[6] = (J21*J32) - (J31*J22);  adj[7] = (J31*J12) - (J11*J32);
                adj[8] = (J11*J22) - (J12*J21);
            }
            for (int kn = 0; kn < EXA_NNODES; ++kn) {
                const double bx = GT(p,kn,0,q)*A(0,0) + GT(p,kn,1,q)*A(0,1) + GT(p,kn,2,q)*A(0,2);
                const double by = GT(p,kn,0,q)*A(1,0) + GT(p,kn,1,q)*A(1,1) + GT(p,kn,2,q)*A(1,2);
                const double bz = GT(p,kn,0,q)*A(2,0) + GT(p,kn,1,q)*A(2,1) + GT(p,kn,2,q)*A(2,2);

                EV(p->ye, kn, 0, e) += c_detJ *
                    (bx * (bx*CM(cmat,0,0) + by*CM(cmat,0,5) + bz*CM(cmat,0,4)) +
                     by * (bx*CM(cmat,5,0) + by*CM(cmat,5,5) + bz*CM(cmat,5,4)) +
                     bz * (bx*CM(cmat,4,0) + by*CM(cmat,4,5) + bz*CM(cmat,4,4)));

                EV(p->ye, kn, 1, e) += c_detJ *
                    (bx * (bx*CM(cmat,5,5) + by*CM(cmat,5,1) + bz*CM(cmat,5,3)) +
                     by * (bx*CM(cmat,1,5) + by*CM(cmat,1,1) + bz*CM(cmat,1,3)) +
                     bz * (bx*CM(cmat,3,5) + by*CM(cmat,3,1) + bz*CM(cmat,3,3)));

                EV(p->ye, kn, 2, e) += c_detJ *
                    (bx * (bx*CM(cmat,4,4) + by*CM(cmat,4,3) + bz*CM(cmat,4,2)) +
                     by * (bx*CM(cmat,3,4) + by*CM(cmat,3,3) + bz*CM(cmat,3,2)) +
                     bz * (bx*CM(cmat,2,4) + by*CM(cmat,2,3) + bz*CM(cmat,2,2)));
            }
        }
#undef A
    }
    memset(diag, 0, (size_t)p->ndof * sizeof(double));
    for (long e = 0; e < p->nelems; ++e)
        for (int a = 0; a < EXA_NNODES; ++a) {
            const int gn = p->conn[e * 8 + a];
            for (int c = 0; c < EXA_DIM; ++c) {
                const long gd = (long)gn * 3 + c;
                if (!EXA_PA_FIXED(p, gd)) diag[gd] += EV(p->ye, a, c, e);
            }
        }
    /* Constrained rows are identity, so their diagonal is 1. Guard against a
     * non-positive entry too: Jacobi must not divide by zero or flip a sign,
     * and MechOperatorJacobiSmoother is constructed with SetPositiveDiagonal. */
    for (long gd = 0; gd < p->ndof; ++gd)
        if (p->fixed[gd] || !(diag[gd] > 0.0)) diag[gd] = 1.0;
}
