// What the SPD rewrite of mfem_spd_factor.cpp is worth on the MFEM function
// that holds the site: PositiveFiniteElement::Project(fe, Trans, I)
// (fem/fe/fe_pos.cpp), the local L2 projection onto a Bernstein element:
//
//   mass_integ.AssembleElementMatrix(*this, Trans, pos_mass);        // SPD
//   mass_integ.AssembleElementMatrix2(fe, *this, Trans, mixed_mass);
//   DenseMatrixInverse pos_mass_inv(pos_mass);                       // LU
//   I.SetSize(dof, fe.GetDof());
//   pos_mass_inv.Mult(mixed_mass, I);                                // solves
//
// This is the ceiling a tessera rewrite of that constructor call to
// DenseMatrixInverse(pos_mass, true) (Cholesky) could reach, measured by hand:
// ../build.sh links this driver against MFEM's fe_pos.cpp
// compiled as it is (stock) and with only that one argument added (manual).
// Everything else is libmfem.a.
//
// For each order p, the target is H1 Bernstein (BasisType::Positive) of order
// p on a hex, n = (p+1)^3; the source is H1 Gauss-Lobatto of order p+1, so its
// dof count differs and Project takes the L2 branch -- what
// GridFunction::ProjectGridFunction does per element geometry when raising the
// order into a Bernstein space.
//
//   ./spd_project_bench_<arm> [seconds per order]    default 1
//
// Prints n, ns per Project call (median of 5 batches), and sum |I_ij| in full
// for comparing arms (LU and Cholesky agree to roundoff, not bit for bit).

#include "mfem.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace mfem;

namespace
{
// Median ns per call of f, in 5 batches calibrated to ~seconds/5 each.
template <typename F>
double time_ns(double seconds, F &&f)
{
   unsigned long reps = 1;
   for (;;)
   {
      auto t0 = std::chrono::steady_clock::now();
      for (unsigned long r = 0; r < reps; ++r) { f(); }
      const double dt =
         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (dt > seconds / 20)
      {
         reps = std::max(1ul, (unsigned long)(reps * (seconds / 5) / dt));
         break;
      }
      reps *= 2;
   }
   std::vector<double> ns;
   for (int b = 0; b < 5; ++b)
   {
      auto t0 = std::chrono::steady_clock::now();
      for (unsigned long r = 0; r < reps; ++r) { f(); }
      ns.push_back(std::chrono::duration<double, std::nano>(
                      std::chrono::steady_clock::now() - t0).count() / reps);
   }
   std::sort(ns.begin(), ns.end());
   return ns[2];
}
} // namespace

int main(int argc, char *argv[])
{
   const double seconds = (argc > 1) ? std::atof(argv[1]) : 1.0;

   // A slightly skewed hex, so the jacobian is not constant and the mass
   // matrices are not trivially scaled reference ones.
   Mesh mesh = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
   mesh.EnsureNodes();
   GridFunction &nodes = *mesh.GetNodes();
   for (int i = 0; i < nodes.Size(); ++i) { nodes(i) += 0.05 * std::sin(1.3 * i); }

   std::printf("%2s %4s %12s %24s\n", "p", "n", "ns/Project", "sum|I|");
   for (int p = 1; p <= 4; ++p)
   {
      H1_FECollection pos_fec(p, 3, BasisType::Positive);
      H1_FECollection src_fec(p + 1, 3, BasisType::GaussLobatto);
      FiniteElementSpace pos_fes(&mesh, &pos_fec), src_fes(&mesh, &src_fec);
      const FiniteElement &pos_fe = *pos_fes.GetFE(0);
      const FiniteElement &src_fe = *src_fes.GetFE(0);
      ElementTransformation &T = *mesh.GetElementTransformation(0);

      DenseMatrix I;
      pos_fe.Project(src_fe, T, I);
      double sum = 0;
      for (int k = 0; k < I.Height() * I.Width(); ++k) { sum += std::abs(I.Data()[k]); }

      const double ns = time_ns(seconds, [&] { pos_fe.Project(src_fe, T, I); });
      std::printf("%2d %4d %12.1f %24.17e\n", p, pos_fe.GetDof(), ns, sum);
   }
   return 0;
}
