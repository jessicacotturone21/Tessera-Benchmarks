// Tessera rules: exact quadrature with the fewest points.
//
// Passed as -include tessera_quadrature.hpp in every arm; everything here is
// gated on TESSERA_ENABLE_ANNOTATIONS, so only the annotated arm sees it.
//
// ---------------------------------------------------------------------------
// THE RULES
// ---------------------------------------------------------------------------
//
// Each rule matches MFEM's AddDomainIntegrator (annotated in
// fem/bilinearform.hpp and fem/linearform.hpp) and needs two things before it
// sets a smaller rule on the integrator being added:
//
//   a fact about the integrator, stated by MFEM's constructor that built it
//   (fem/bilininteg.hpp, fem/lininteg.hpp; annotations/mfem.patch):
//
//     affine_coefficient(i)  MassIntegrator / DiffusionIntegrator i has an
//                            affine coefficient -- here, a constant -- and no
//                            integration rule of its own: built from a
//                            ConstantCoefficient, or with no coefficient
//                            (MFEM uses 1) and no rule (ir == 0)
//     constant_source(i)     DomainLFIntegrator i has a constant source and
//                            no rule of its own: built from a
//                            ConstantCoefficient
//
//   C++ overload resolution picks the ConstantCoefficient constructor at
//   compile time, so a program that passes a constant states nothing. An
//   integrator built from a FunctionCoefficient gets no fact, and its add is
//   left alone. None of this can be checked at run time: a FunctionCoefficient
//   is arbitrary code.
//
//   a check of the mesh, run when the program reaches the add
//   (quad.affine_hexes below): every element is a hexahedron, and the image of
//   the reference cube under an affine map. A trilinear hex, MFEM's usual
//   "linear" mesh, need not be; Mesh::IsAffine (added by
//   annotations/mfem.patch) tests it.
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
//   domain source, constant:                       integrand degree <= p
//     -> order p. MFEM's default is 2p (fem/lininteg.cpp:152).
//
// The order is computed from the space's order p when the program runs, so
// one rule covers every p.
#ifndef MFEM_TESSERA_QUADRATURE_HPP
#define MFEM_TESSERA_QUADRATURE_HPP

#ifdef TESSERA_ENABLE_ANNOTATIONS

#include "mfem.hpp"

// Mass and diffusion with an affine coefficient: order 2p + 1.
#pragma optimize                                                               \
    "if affine_coefficient(i) && quad.affine_hexes(f) != 0, mfem.add_domain_integrator(f, i) -> quad.use_exact_rule(i, f); mfem.add_domain_integrator(f, i)"

// A constant source: order p.
#pragma optimize                                                               \
    "if constant_source(i) && quad.affine_hexes_lf(b) != 0, mfem.add_domain_lf_integrator(b, i) -> quad.use_exact_lf_rule(i, b); mfem.add_domain_lf_integrator(b, i)"

// ---------------------------------------------------------------------------
// The helpers the rules name. They only call MFEM's own functions.
// ---------------------------------------------------------------------------

// Every element is a hexahedron and an affine image of the reference cube.
static bool tq_affine_hexes(const mfem::FiniteElementSpace &fes) {
  mfem::Mesh &mesh = *fes.GetMesh();
  return mesh.GetNumGeometries(3) == 1 &&
         mesh.GetTypicalElementGeometry() == mfem::Geometry::CUBE &&
         mesh.IsAffine();
}

__attribute__((pure_tessera_op("quad.affine_hexes(f)"), noinline)) static bool
tq_affine_hexes_bf(mfem::BilinearForm *f) {
  return tq_affine_hexes(*f->FESpace());
}

__attribute__((pure_tessera_op("quad.affine_hexes_lf(b)"),
               noinline)) static bool
tq_affine_hexes_lf(mfem::LinearForm *b) {
  return tq_affine_hexes(*b->FESpace());
}

// The Gauss rule of order 2p + 1 on the cube, p the order of f's space.
__attribute__((tessera_op("quad.use_exact_rule(i, f)"), noinline)) static void
tq_use_exact_rule(mfem::BilinearFormIntegrator *i, mfem::BilinearForm *f) {
  const int p = f->FESpace()->FEColl()->GetOrder();
  i->SetIntegrationRule(mfem::IntRules.Get(mfem::Geometry::CUBE, 2 * p + 1));
}

// The Gauss rule of order p on the cube, p the order of b's space.
__attribute__((tessera_op("quad.use_exact_lf_rule(i, b)"),
               noinline)) static void
tq_use_exact_lf_rule(mfem::LinearFormIntegrator *i, mfem::LinearForm *b) {
  const int p = b->FESpace()->FEColl()->GetOrder();
  i->SetIntegrationRule(mfem::IntRules.Get(mfem::Geometry::CUBE, p));
}

#endif // TESSERA_ENABLE_ANNOTATIONS

#endif // MFEM_TESSERA_QUADRATURE_HPP
