// Driver for dual_coeffs_kernel.C. Built once, with g++, and linked into
// every arm: only the kernel differs between arms.
//
// For each element type, the inputs are what FE<Dim,LAGRANGE>::
// reinit_default_dual_shape_coeffs passes compute_dual_shape_coeffs: the
// element's LAGRANGE shape functions at the points of QGauss(dim, default
// quadrature order), and that rule's weights. Mortar methods compute these on
// every lower-dimensional interface element (EDGE*, TRI*, QUAD*); the 3D
// elements are there for the larger n.
//
//   ./dual_coeffs_bench_<arm> [seconds per element type]   default 0.5
//   ./dual_coeffs_bench_<arm> [seconds] solve
//
// The second form times only the solve, on the same matrices: a fresh copy of
// A, then the n solves the kernel does, with libMesh's lu_solve and with its
// cholesky_solve. It runs in the driver, so it is the same in every arm; it
// says what the rewrite can gain at most, apart from the rest of the kernel.
//
// Per element type, prints the matrix size, ns per compute_dual_shape_coeffs
// call (median of 5 timed batches), and two checks on the dual coefficients:
//   resid  max |A C - D|, A and D assembled here independently: the solve is
//          right whichever factorization did it;
//   sum    sum |C_ij|, printed in full so the run script can compare arms.

#include "libmesh/libmesh.h"
#include "libmesh/mesh.h"
#include "libmesh/mesh_generation.h"
#include "libmesh/elem.h"
#include "libmesh/fe.h"
#include "libmesh/fe_type.h"
#include "libmesh/quadrature_gauss.h"
#include "libmesh/dense_matrix.h"
#include "libmesh/dense_vector.h"
#include "libmesh/enum_elem_type.h"
#include "libmesh/enum_order.h"
#include "libmesh/string_to_enum.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace libMesh;

void compute_dual_shape_coeffs (const Elem * elem,
                                FEFamily family,
                                const std::vector<Real> & JxW,
                                const std::vector<std::vector<Real>> & phi_vals,
                                DenseMatrix<Real> & dual_coeff);

namespace
{
struct Case { ElemType type; Order order; };

// Median ns per call of f, in 5 batches calibrated to ~seconds/5 each.
template <typename F>
double time_ns(double seconds, F && f)
{
  unsigned long reps = 1;
  for (;;)
    {
      auto t0 = std::chrono::steady_clock::now();
      for (unsigned long r = 0; r < reps; ++r)
        f();
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (dt > seconds / 20) { reps = std::max(1ul, (unsigned long)(reps * (seconds / 5) / dt)); break; }
      reps *= 4;
    }
  std::vector<double> ns;
  for (int b = 0; b < 5; ++b)
    {
      auto t0 = std::chrono::steady_clock::now();
      for (unsigned long r = 0; r < reps; ++r)
        f();
      ns.push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps);
    }
  std::sort(ns.begin(), ns.end());
  return ns[2];
}

void build_one_element(Mesh & mesh, ElemType type)
{
  switch (Elem::type_to_dim_map[type])
    {
    case 1: MeshTools::Generation::build_line(mesh, 1, 0., 1., type); break;
    case 2: MeshTools::Generation::build_square(mesh, 1, 1, 0., 1., 0., 1., type); break;
    default: MeshTools::Generation::build_cube(mesh, 1, 1, 1, 0., 1., 0., 1., 0., 1., type);
    }
}
}

int main(int argc, char ** argv)
{
  LibMeshInit init(argc, argv);
  const double seconds = (argc > 1) ? std::atof(argv[1]) : 0.5;
  const bool solve_only = (argc > 2) && std::string(argv[2]) == "solve";

  const std::vector<Case> cases = {
    {EDGE2, FIRST}, {EDGE3, SECOND},
    {TRI3, FIRST}, {QUAD4, FIRST}, {TRI6, SECOND}, {QUAD8, SECOND}, {QUAD9, SECOND},
    {TET4, FIRST}, {HEX8, FIRST}, {TET10, SECOND}, {HEX20, SECOND}, {HEX27, SECOND}};

  if (solve_only)
    std::printf("%-6s %3s %12s %12s %8s %12s\n", "elem", "n", "lu ns", "chol ns", "lu/chol", "kernel share");
  else
    std::printf("%-6s %3s %4s %12s %10s %24s\n", "elem", "n", "nqp", "ns/call", "resid", "sum|C|");

  for (const Case & c : cases)
    {
      Mesh mesh(init.comm());
      build_one_element(mesh, c.type);
      const Elem * elem = mesh.elem_ptr(0);
      const unsigned int dim = elem->dim();

      // As reinit_default_dual_shape_coeffs builds it.
      FEType fe_type(c.order, LAGRANGE);
      QGauss qrule(dim, fe_type.default_quadrature_order());
      std::unique_ptr<FEBase> fe = FEBase::build(dim, fe_type);
      fe->attach_quadrature_rule(&qrule);
      const std::vector<std::vector<Real>> & phi = fe->get_phi();
      fe->reinit(elem);
      const std::vector<Real> weights = qrule.get_weights();
      const std::vector<std::vector<Real>> phi_vals = phi;
      const unsigned int n = phi_vals.size(), nqp = weights.size();

      DenseMatrix<Real> C;
      compute_dual_shape_coeffs(elem, LAGRANGE, weights, phi_vals, C);
      const double kernel_ns = time_ns(seconds, [&] {
        compute_dual_shape_coeffs(elem, LAGRANGE, weights, phi_vals, C);
      });

      // A and D (QUAD8/TRI6 transform included) assembled here rather than
      // taken from the kernel.
      DenseMatrix<Real> A(n, n), D(n, n);
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int q = 0; q < nqp; ++q)
          {
            D(i,i) += weights[q]*phi_vals[i][q];
            for (unsigned int j = 0; j < n; ++j)
              A(i,j) += weights[q]*phi_vals[i][q]*phi_vals[j][q];
          }
      if ((c.type == TRI6 || c.type == QUAD8) && n == elem->n_nodes())
        for (unsigned int m = elem->n_vertices(); m < n; ++m)
          for (unsigned int v = 0; v < elem->n_second_order_adjacent_vertices(m); ++v)
            {
              const unsigned int vertex = elem->second_order_adjacent_vertex(m, v);
              D(vertex, vertex) += D(m,m)/5;
              D(vertex, m)      -= D(m,m)/5;
            }

      if (solve_only)
        {
          // What the kernel's solve loop does, alone: factor a fresh copy of
          // A on the first solve, reuse it for the other n-1.
          auto solves = [&](bool cholesky) {
            DenseMatrix<Real> Af(A);
            DenseVector<Real> b(n), x(n);
            for (unsigned int j = 0; j < n; ++j)
              {
                for (unsigned int i = 0; i < n; ++i)
                  b(i) = D(i,j);
                if (cholesky)
                  Af.cholesky_solve(b, x);
                else
                  Af.lu_solve(b, x);
              }
          };
          const double lu_ns = time_ns(seconds, [&] { solves(false); });
          const double ch_ns = time_ns(seconds, [&] { solves(true); });
          std::printf("%-6s %3u %12.1f %12.1f %7.2fx %11.0f%%\n",
                      Utility::enum_to_string(c.type).c_str(), n, lu_ns, ch_ns,
                      lu_ns / ch_ns, 100 * lu_ns / kernel_ns);
          continue;
        }

      // Independent check that A C = D.
      double resid = 0, sum = 0;
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int j = 0; j < n; ++j)
          {
            double acij = 0;
            for (unsigned int k = 0; k < n; ++k)
              acij += A(i,k)*C(k,j);
            resid = std::max(resid, std::abs(acij - D(i,j)));
            sum += std::abs(C(i,j));
          }

      std::printf("%-6s %3u %4u %12.1f %10.2e %24.17e\n",
                  Utility::enum_to_string(c.type).c_str(), n, nqp, kernel_ns, resid, sum);
    }
  return 0;
}
