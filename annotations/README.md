# Library-side annotations

The Tessera annotations that live in the libraries' own headers, not in the benchmark programs. Each benchmark's
`build.sh` compiles against these trees as listed in `../env.sh`. Each patch is `git diff` of the tree against the
upstream commit below, apart from OpenBLAS, which is a diff of its installed headers against the originals.

| patch | tree (`env.sh`) | upstream base | what it adds | used by |
|---|---|---|---|---|
| `petsc.patch` | `PETSC_DIR` | petsc/petsc v3.25.6, `3dea156cdc4` | `tessera_op` on KSPSetOperators, KSPSetType, MatSetOption; `tessera_unchanged` on MatMult, MatCreateVecs, MatSetOption (it sets a flag, not the entries); `__attribute__((noescape))` on A of MatMult and MatCreateVecs, which hold on to no pointer to it (KSPSetOperators has none: the KSP stores A and P); the rule `if SPD(A), ksp_set_operators -> mat_set_option(MAT_SPD); ksp_set_type(KSPCG); ksp_set_operators` (always on) | petsc-bench-kspsolve, petsc-ksp-tutorials, petiga-poisson3d, three-library-interop |
| `petiga.patch` | `PETIGA_DIR` | dalcinl/PetIGA `cc362e1` | the fact `IGAComputeSystem(...) tessera_guarantees("SPD(A)")`; `__attribute__((noescape))` on its A, and on IGACreateMat's `mat`, neither of which the IGA ends up holding (the Mat holds the IGA, not the reverse); `tessera_unchanged("iga")` on IGACreateMat | petiga-poisson3d |
| `mfem.patch` | `MFEM_DIR` (its source also serves `MFEM_NOARCH_DIR`, `MFEM_MPI_DIR`) | mfem/mfem `1c19aba72a` | `tessera_op`s on DenseMatrix and kernels (small-matrix rules) and on `BilinearForm`/`LinearForm::AddDomainIntegrator` (quadrature rules); the integrator facts the quadrature rules read: `affine_coefficient(this)` on `MassIntegrator`/`DiffusionIntegrator` built from a `ConstantCoefficient` (a new inline overload) or with no rule (`if ir == 0`), `constant_source(this)` on `DomainLFIntegrator` built from a `ConstantCoefficient` (a new inline overload); adds `Mesh::IsAffine`, which the quadrature rules' mesh check calls (the only change that needs libmfem rebuilt); gated on `MFEM_ENABLE_TESSERA_ANNOTATIONS` | mfem-quadrature, mfem-dense-matrix |
| `mfem-exaconstit.patch` | `EXA_BUILDS/mfem` | rcarson3/mfem `a6bb7b7c2` (ExaConstit's fork) | the DenseMatrix/kernels annotations above, for ExaConstit's MFEM | exaconstit-defgrad |
| `mpfr.patch` | `MPFR_DIR` | mpfr `f32587226` | `tessera_op`s on the MPFR functions the rules use; the pow -> sqrt (value-guarded) and mul_ui/div_ui by a power of two rules; gated on `MPFR_ENABLE_TESSERA_ANNOTATIONS` | gawk-pow-to-sqrt, mpfr-rewrites, polynomial-certify, three-library-interop, sollya-interval-mul (macro check) |
| `mpfi.patch` | `MPFI_DIR` | mpfi `918adee` | `tessera_op`s and the mul_ui/div_ui power-of-two rules for MPFI; gated on `MPFI_ENABLE_TESSERA_ANNOTATIONS` | polynomial-certify, sollya-interval-mul |
| `sollya.patch` | `SOLLYA_DIR` | sollya `f7f449cc` | the two guarded fast paths of `sollya_mpfi_mul` in `mpfi-compat.h`; gated on `SOLLYA_ENABLE_TESSERA_ANNOTATIONS` | sollya-interval-mul |
| `libmesh.patch` | `LIBMESH_SRC` | libMesh `a8b8c28a94` | `tessera_op` on DenseMatrix::lu_solve / cholesky_solve and the SPD rule; gated on `LIBMESH_ENABLE_TESSERA_ANNOTATIONS` | libmesh-dual-coeffs |
| `openblas-lapacke.patch` | `OPENBLAS_DIR/include` | OpenBLAS `v0.3.34-83-g0c5fc4552`, installed `lapacke.h`, `cblas.h` | `tessera_op`s on LAPACKE_dgesv/dposv (and getrf/getri, cblas_dgemv) and the rule `if SPD(a), gesv -> posv`; gated on `TESSERA_ENABLE_ANNOTATIONS` | ridge-regression, polynomial-certify, three-library-interop |

To apply one to a fresh checkout of its upstream commit: `git apply annotations/<lib>.patch`. For OpenBLAS:
`patch -p1 -d $OPENBLAS_DIR < annotations/openblas-lapacke.patch`.

Rules that belong to a benchmark rather than to a library stay with that benchmark:

- `applications/mfem-quadrature/src/tessera_quadrature.hpp`: the quadrature-order rules.
- `kernels/mfem-dense-matrix/src/tessera_mfem_dense_rules.hpp`: the small-matrix rules, also used by exaconstit-defgrad.
- `kernels/mpfr-rewrites/src/tessera_mpfr_rules.h`: the microbenchmarks' rules.
- The `.mlir` fixtures of the two MLIR-level ExaConstit kernels.
