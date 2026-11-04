// The application for the rules in tessera_quadrature.hpp.
//
// Solves -div(kappa grad u) + kappa u = f on the unit cube, sheared into
// parallelepipeds (an affine mesh that is not axis-aligned), u = 0 on the
// boundary, with H1 elements of order p, by CG preconditioned with Jacobi.
// kappa = 1 + x/2 + y/4 + z/8 has degree 1; f is 1, or with -src 1 a
// polynomial of degree 1.
//
// What the scientist knows: kappa has degree <= 1, and f is constant (or
// degree <= 1). quad_bench.tessera.cpp states it, on statements; quad_bench.cpp
// is the same file without those lines, and is what the gxx and rcbase arms
// build. Nothing else in either file is about Tessera.
//
// Prints the quadrature points per element each integrator assembled with
// (so a reader can see whether the rewrite fired), the time of each phase,
// and the solution's norm, which must agree across arms to solver tolerance.
//
//   quad_bench_<arm> [-p 3] [-r 3] [-pa | -no-pa] [-src 0|1] [-dump file]
#include "mfem.hpp"
#include <fstream>
#include <iostream>

using namespace mfem;
using namespace std;

static real_t kappa_fn(const Vector &x)
{
   return 1.0 + 0.5*x(0) + 0.25*x(1) + 0.125*x(2);
}

static real_t source_fn(const Vector &x)
{
   return 1.0 + x(0) - 0.5*x(1) + 0.25*x(2);
}

static void shear(const Vector &x, Vector &y)
{
   y = x;
   y(0) += 0.4*x(1) + 0.2*x(2);
   y(1) += 0.3*x(2);
   y(2) *= 1.5;
}

static int NumPoints(const Integrator *integ, const FiniteElementSpace &fes,
                     bool rhs)
{
   if (const IntegrationRule *ir = integ->GetIntRule())
   {
      return ir->GetNPoints();
   }
   const FiniteElement &fe = *fes.GetTypicalFE();
   ElementTransformation &T = *fes.GetMesh()->GetElementTransformation(0);
   if (rhs) { return IntRules.Get(fe.GetGeomType(), 2*fe.GetOrder()).GetNPoints(); }
   if (dynamic_cast<const MassIntegrator*>(integ))
   {
      return MassIntegrator::GetRule(fe, fe, T).GetNPoints();
   }
   return DiffusionIntegrator::GetRule(fe, fe).GetNPoints();
}

int main(int argc, char *argv[])
{
   int order = 3, ref = 3, src = 0;
   bool pa = true;
   const char *dump = "";
   OptionsParser args(argc, argv);
   args.AddOption(&order, "-p", "--order", "Polynomial degree p.");
   args.AddOption(&ref, "-r", "--refine", "Uniform refinements of a 4^3 mesh.");
   args.AddOption(&pa, "-pa", "--partial-assembly", "-no-pa",
                  "--sparse-assembly", "Partial or sparse-matrix assembly.");
   args.AddOption(&src, "-src", "--source", "0: f = 1, 1: f of degree 1.");
   args.AddOption(&dump, "-dump", "--dump", "Write the solution vector here.");
   args.ParseCheck(cout);

   Mesh mesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
   for (int l = 0; l < ref; l++) { mesh.UniformRefinement(); }
   mesh.Transform(shear);

   H1_FECollection fec(order, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);
   Array<int> ess_tdof_list;
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);
   cout << "p " << order << " elements " << mesh.GetNE()
        << " unknowns " << fes.GetTrueVSize()
        << (pa ? " partial" : " sparse") << " assembly, source degree "
        << src << endl;

   FunctionCoefficient kappa(kappa_fn);
   ConstantCoefficient one(1.0);
   FunctionCoefficient source(source_fn);

   BilinearForm *a = new BilinearForm(&fes);
   if (pa) { a->SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   {
      BilinearFormIntegrator *diffusion = new DiffusionIntegrator(kappa);
      TESSERA_GUARANTEES("affine_coefficients(a)");
      a->AddDomainIntegrator(diffusion);
      BilinearFormIntegrator *mass = new MassIntegrator(kappa);
      TESSERA_GUARANTEES("affine_coefficients(a)");
      a->AddDomainIntegrator(mass);
   }

   LinearForm *b = new LinearForm(&fes);
   if (src == 0)
   {
      LinearFormIntegrator *integ = new DomainLFIntegrator(one);
      TESSERA_GUARANTEES("constant_sources(b)");
      b->AddDomainIntegrator(integ);
   }
   else
   {
      LinearFormIntegrator *integ = new DomainLFIntegrator(source);
      TESSERA_GUARANTEES("affine_sources(b)");
      b->AddDomainIntegrator(integ);
   }

   cout << "points per element: diffusion "
        << NumPoints((*a->GetDBFI())[0], fes, false) << ", mass "
        << NumPoints((*a->GetDBFI())[1], fes, false) << ", source "
        << NumPoints((*b->GetDLFI())[0], fes, true) << endl;

   StopWatch sw_a, sw_b, sw_form, sw_solve;
   sw_a.Start();
   a->Assemble();
   sw_a.Stop();
   sw_b.Start();
   b->Assemble();
   sw_b.Stop();

   GridFunction x(&fes);
   x = 0.0;
   OperatorPtr A;
   Vector B, X;
   sw_form.Start();
   a->FormLinearSystem(ess_tdof_list, x, *b, A, X, B);
   OperatorJacobiSmoother M(*a, ess_tdof_list);
   sw_form.Stop();

   CGSolver cg;
   cg.SetRelTol(1e-10);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(5000);
   cg.SetPrintLevel(0);
   cg.SetPreconditioner(M);
   cg.SetOperator(*A);
   sw_solve.Start();
   cg.Mult(B, X);
   sw_solve.Stop();

   cout.precision(6);
   cout << "TIME assemble_form " << sw_a.RealTime()
        << " assemble_rhs " << sw_b.RealTime()
        << " form_system " << sw_form.RealTime()
        << " solve " << sw_solve.RealTime()
        << " iterations " << cg.GetNumIterations() << endl;
   cout.precision(17);
   cout << "CHECK norm " << X.Norml2() << " max " << X.Normlinf() << endl;
   if (dump[0])
   {
      ofstream out(dump);
      out.precision(17);
      X.Print(out, 1);
   }

   delete b;
   delete a;
   return 0;
}
