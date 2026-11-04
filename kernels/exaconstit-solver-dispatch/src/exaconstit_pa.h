/* ExaConstit's ACTUAL partial-assembly operator, ported to plain C.
 *
 * This is not a model of ExaConstit's operator -- it is ExaConstit's operator.
 * Three kernels are transcribed from the source with their loop structure,
 * index expressions and memory layouts preserved:
 *
 *   exa_pa_transform_4d   <- TransformMatGradTo4D,
 *                            src/utilities/assembly_ops.hpp:489-579
 *   exa_pa_assemble_d     <- ExaNLFIntegrator::AssembleGradPA,
 *                            src/fem_operators/mechanics_integrators.cpp:439-544
 *   exa_pa_apply          <- ExaNLFIntegrator::AddMultGradPA,
 *                            src/fem_operators/mechanics_integrators.cpp:628-666
 *
 * AddMultGradPA is the hot loop of a PA run: it is the Jacobian action, called
 * once per Krylov iteration of every Newton step.
 *
 * WHAT HAD TO BE SUPPLIED, AND WHY IT IS NOT A LIBERTY
 *
 * ExaConstit's PA kernels operate on E-VECTORS (element-local, nnodes x dim x
 * nelems); MFEM's ElementRestriction does the gather/scatter between those and
 * the global L-vector, so that code is not in ExaConstit at all. Here it is a
 * structured hex8 grid with the standard node numbering, which is exactly what
 * ElementRestriction reduces to on a Cartesian mesh.
 *
 * Also supplied: trilinear hex8 shape-function derivatives at the 2x2x2 Gauss
 * points (MFEM's el.CalcDShape, reference element [0,1]^3), and the Jacobians of
 * a uniform grid, which are h*I. Both are standard FEM, not modelling choices.
 *
 * RAJA LAYOUTS ARE REPRODUCED, NOT JUST THE ARITHMETIC. make_permuted_layout's
 * perm lists indices slowest-varying first, so e.g.
 *   Gt  perm3{2,1,0} on {nnodes,dim,nqpts}  -> Gt(i,j,q) = g[q*nnodes*dim + j*nnodes + i]
 *   D   RAJA::Layout<DIM6> with no perm     -> plain row-major
 * Getting these right matters: they are the access pattern the measurement is
 * about, not an implementation detail.
 *
 * THE SYMMETRY PROPERTY
 *
 * D_{ikln} = adj(J)_{ji} C_{jklm} adj(J)_{mn} / det(J) * w, and the assembled
 * operator is symmetric exactly when the 4th-order tangent C has MAJOR symmetry
 * (C_{ijkl} = C_{klij}), which holds exactly when the 6x6 Voigt tangent cmat is
 * symmetric. TransformMatGradTo4D already builds in the MINOR symmetries
 * unconditionally; major symmetry is the one that depends on the material.
 * exa_pa_check_symmetry() verifies this numerically rather than trusting it.
 *
 * ONE MODELLING CHOICE, STATED PLAINLY: a single 6x6 tangent is shared by every
 * quadrature point. In a real run the tangent varies point to point, and a guard
 * on one matrix cannot be sound for all of them. Sharing one tangent is the case
 * of a single material region in a uniform state -- real for an elastic step --
 * and it makes `symmetric(cmat)` exactly sound for the whole operator rather
 * than a representative sample.
 */
#ifndef EXACONSTIT_PA_H
#define EXACONSTIT_PA_H

#define EXA_DIM 3
#define EXA_NNODES 8   /* hex8 */
#define EXA_NQPTS 8    /* 2x2x2 Gauss */

typedef struct {
    long nx, ny, nz;       /* elements per direction */
    long nelems, nnodes_g; /* elements, global nodes */
    long ndof;             /* 3 * nnodes_g */
    int *conn;             /* nelems * 8 global node ids */
    int *fixed;            /* ndof mask: essential BC on the z=0 face */
    double *grad;          /* Gt: nqpts * dim * nnodes   (perm3{2,1,0}) */
    double *jacobian;      /* dim*dim*nqpts*nelems       (perm4{3,2,1,0}) */
    double *W;             /* nqpts quadrature weights */
    double *pa_mat;        /* 4D tangent: 81 * nqpts * nelems (perm6) */
    double *pa_dmat;       /* D: nelems*nqpts*81, row-major */
    double *xe, *ye;       /* E-vectors, nnodes*dim*nelems (perm3{2,1,0}) */
} exa_pa;

/* Build mesh, shape derivatives, jacobians. Element size h = 1/nx etc. */
exa_pa *exa_pa_create(long nx, long ny, long nz);
void exa_pa_destroy(exa_pa *p);

/* TransformMatGradTo4D, for one shared 6x6 tangent replicated to every point. */
void exa_pa_transform_4d(exa_pa *p, const double *cmat);

/* AssembleGradPA's D = adj(J)^T C adj(J) * w/det(J) loop. Call after
 * exa_pa_transform_4d; this is the per-Newton-step setup. */
void exa_pa_assemble_d(exa_pa *p);

/* AddMultGradPA: the Jacobian action on a global vector. Gathers to an
 * E-vector, runs the ported kernel, scatters back. y is overwritten. */
void exa_pa_apply(exa_pa *p, const double *x, double *y);

/* AssembleGradDiagonalPA: the PA diagonal ExaConstit feeds to its Jacobi
 * smoother (mechanics_operator.cpp:53). diag must hold ndof doubles; entries on
 * constrained dofs and any non-positive entry are set to 1. */
void exa_pa_diagonal(exa_pa *p, const double *cmat, double *diag);

/* max |x^T A y - y^T A x| over random probes, relative to |x^T A y|. Should be
 * round-off when cmat is symmetric and O(1) when it is not. */
double exa_pa_check_symmetry(exa_pa *p, int probes);

#endif /* EXACONSTIT_PA_H */
