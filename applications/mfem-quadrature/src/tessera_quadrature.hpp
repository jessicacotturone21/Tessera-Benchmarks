// Tessera rules: exact quadrature with the fewest points, from declared facts.
//
// Passed as -include tessera_quadrature.hpp in every arm; everything here is
// gated on TESSERA_ENABLE_ANNOTATIONS, so only the annotated arm sees it.
// Every op a rule matches, queries or calls is one of MFEM's own functions,
// annotated where MFEM declares it (gated on MFEM_ENABLE_TESSERA_ANNOTATIONS):
//
//   matched   BilinearForm::AddDomainIntegrator, LinearForm::AddDomainIntegrator
//   queried   BilinearForm::FESpace, LinearForm::FESpace,
//             FiniteElementSpace::FEColl, FiniteElementSpace::GetMesh,
//             FiniteElementCollection::GetOrder,
//             Mesh::GetTypicalElementGeometry, Mesh::GetNumGeometries,
//             Mesh::IsAffine
//   called    IntegrationRules::Get, Integrator::SetIntegrationRule
//
// and the rules name MFEM's own global `mfem::IntRules` and its constant
// `mfem::Geometry::CUBE`, which the plugin resolves when it reads them.
//
// ---------------------------------------------------------------------------
// THE FACTS (stated by the application, on a statement; see quad_bench.tessera.cpp)
// ---------------------------------------------------------------------------
//
//   affine_coefficients(f)   the next domain integrator added to bilinear
//                            form f is a MassIntegrator or DiffusionIntegrator
//                            whose coefficient is an affine function of x --
//                            total degree <= 1, constants included -- with no
//                            integration rule of its own
//   constant_sources(b)      the next domain integrator added to linear form b
//                            is a DomainLFIntegrator whose source is constant,
//                            with no integration rule of its own
//   affine_sources(b)        ... whose source is an affine function of x
//
// Each is a fact about one integrator, stated on the form because MFEM code
// adds an integrator it never names: a.AddDomainIntegrator(new ...). So each
// is stated right before the add it is about, and only where it is true of
// that add. The add ends it: AddDomainIntegrator doesn't preserve it, since
// the integrator after it may be anything. SetAssemblyLevel, which adds none,
// does (annotations/mfem.patch).
//
// Affine, not "degree 1 in each coordinate": an affine map keeps an affine
// function affine, but makes xy, which is degree 1 in x and in y, degree 2.
//
// None can be checked by the program: a FunctionCoefficient is arbitrary
// code. The integrator kind and "no rule of its own" are part of each fact
// because a rule cannot test them (a C++ type, and a pointer compared with
// null).
//
// The rest of each condition -- a single element geometry, that it is the
// hexahedron, and that every element is the image of the reference element
// under an affine map (a trilinear hex, MFEM's usual "linear" mesh, need not
// be) -- is checked at run time by the guard Tessera emits, by calling MFEM's
// own queries. The order p is read at run time too, and the rule
// computes the quadrature order from it.
//
// ---------------------------------------------------------------------------
// WHY THE REWRITES ARE EXACT
// ---------------------------------------------------------------------------
//
// Gauss-Legendre with n points per direction integrates degree 2n-1 exactly.
// On an affine element of degree p:
//
//   mass, diffusion, coefficient of degree k <= 1: integrand degree <= 2p + k
//     -> order 2p + 1, n = p + 1. MFEM's defaults on hexes are order
//        2p + OrderW() = 2p + 2 for mass (fem/bilininteg.cpp:1465) and
//        2p + dim - 1 for diffusion (fem/bilininteg.cpp:1359): n = p + 2 in
//        3D. Both pad for the rational Jacobian of a general trilinear hex.
//   domain source of degree k:                    integrand degree <= p + k
//     -> order p + k. MFEM's default is 2p (fem/lininteg.cpp:152).
//
// The order is computed in the rule from the space's order p, so one rule
// per call covers every p.
#ifndef MFEM_TESSERA_QUADRATURE_HPP
#define MFEM_TESSERA_QUADRATURE_HPP

#ifdef TESSERA_ENABLE_ANNOTATIONS

#include "mfem.hpp"

// MFEM pre-builds its geometry kernels (fem/qinterp/det.cpp, grad_by_nodes.cpp)
// only for some numbers of points; the smaller rules land on others at p = 1,
// 2 and 4-8, where MFEM runs its generic kernel instead. That slows only the
// setup of partial assembly, a small part of a run, and gives the same
// answer. MFEM's own default rule misses them as well, at p = 1 and 3-8.

// Bilinear forms: mass and diffusion, affine coefficient -> order 2p + 1.
#pragma optimize "if affine_coefficients(f) && mfem.mesh_typical_geometry(mfem.fes_mesh(mfem.form_fespace(f))) == mfem::Geometry::CUBE && mfem.mesh_num_geometries(mfem.fes_mesh(mfem.form_fespace(f)), 3) == 1 && mfem.mesh_is_affine(mfem.fes_mesh(mfem.form_fespace(f))) != 0, mfem.add_domain_integrator(f, i) -> mfem.set_integration_rule(i, mfem.int_rules_get(mfem::IntRules, mfem::Geometry::CUBE, 2 * mfem.fec_order(mfem.fes_fec(mfem.form_fespace(f))) + 1)); mfem.add_domain_integrator(f, i)"

// Linear forms: affine source -> order p + 1.
#pragma optimize "if affine_sources(b) && mfem.mesh_typical_geometry(mfem.fes_mesh(mfem.lform_fespace(b))) == mfem::Geometry::CUBE && mfem.mesh_num_geometries(mfem.fes_mesh(mfem.lform_fespace(b)), 3) == 1 && mfem.mesh_is_affine(mfem.fes_mesh(mfem.lform_fespace(b))) != 0, mfem.add_domain_lf_integrator(b, i) -> mfem.set_integration_rule(i, mfem.int_rules_get(mfem::IntRules, mfem::Geometry::CUBE, mfem.fec_order(mfem.fes_fec(mfem.lform_fespace(b))) + 1)); mfem.add_domain_lf_integrator(b, i)"

// Linear forms: constant source -> order p.
#pragma optimize "if constant_sources(b) && mfem.mesh_typical_geometry(mfem.fes_mesh(mfem.lform_fespace(b))) == mfem::Geometry::CUBE && mfem.mesh_num_geometries(mfem.fes_mesh(mfem.lform_fespace(b)), 3) == 1 && mfem.mesh_is_affine(mfem.fes_mesh(mfem.lform_fespace(b))) != 0, mfem.add_domain_lf_integrator(b, i) -> mfem.set_integration_rule(i, mfem.int_rules_get(mfem::IntRules, mfem::Geometry::CUBE, mfem.fec_order(mfem.fes_fec(mfem.lform_fespace(b))))); mfem.add_domain_lf_integrator(b, i)"

// A fact stated on a statement, about an object in scope or the object a
// pointer in scope points to. Empty in the other arms.
#define TESSERA_GUARANTEES(...) __attribute__((tessera_guarantees(__VA_ARGS__)))

#else

#define TESSERA_GUARANTEES(...)

#endif // TESSERA_ENABLE_ANNOTATIONS

#endif // MFEM_TESSERA_QUADRATURE_HPP
