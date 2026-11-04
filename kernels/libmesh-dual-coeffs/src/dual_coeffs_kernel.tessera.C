// The input program: libMesh's FEGenericBase<Real>::compute_dual_shape_coeffs
// (src/fe/fe_base.C:804 at a8b8c28a94), as it was before f8c35d3ec4 made the
// rewrite by hand:
//
//   -    A.lu_solve(Dcol, coeffcol);
//   +    A.cholesky_solve(Dcol, coeffcol);
//
// Only the solver call is reverted. f8c35d3ec4 also removed a debug-only
// determinant warning; that is a separate change and is not brought back.
//
// Differences from fe_base.C, all mechanical:
//   - a free function: _elem, get_family() and the dual_coeff member become
//     parameters;
//   - A is named through a pointer (see below);
//   - in dual_coeffs_kernel.tessera.C only, the SPD fact.
// dual_coeffs_kernel.manual.C is the hand rewrite instead, i.e. fe_base.C as
// it is today, as the reference the Tessera arm should match.
//
// WHY A IS A POINTER. A fact stated on a statement is about the object a
// handle points to; the plugin rejects one about a stack object ("'A' is not
// a pointer"), and the property walk only follows handles loaded from a stack
// slot. So the object is reached through `A`.
//
// WHY THE FACT IS INSIDE THE LOOP. Stated once, after assembly, it never
// reaches the call: the walk leaves the loop body, finds lu_solve given A in
// the loop, and lu_solve may change A -- it does, it factors A in place. The
// fact is true where it now sits: the matrix A stands for is the same SPD
// Gram matrix on every iteration. After the rewrite, iteration 0 computes the
// Cholesky factor and the others reuse it, as the hand rewrite does.
//
// THE FACT. A(i,j) = sum_q JxW[q] phi_i(q) phi_j(q) is a weighted Gram
// matrix: for any c, c^T A c = sum_q JxW[q] (sum_i c_i phi_i(q))^2 >= 0, and
// > 0 for c != 0 exactly when the weights are positive and the phi_i sampled
// at the quadrature points are linearly independent. Both hold for the
// default QGauss rule reinit_default_dual_shape_coeffs uses. A custom or too
// coarse rule (MOOSE passes its own through reinit_dual_shape_coeffs) can
// break the second condition and make A singular, where neither solve helps.

#include "libmesh/libmesh_common.h"
#include "libmesh/dense_matrix.h"
#include "libmesh/dense_vector.h"
#include "libmesh/elem.h"
#include "libmesh/enum_fe_family.h"
#include "libmesh/int_range.h"

#include <vector>

using namespace libMesh;

void compute_dual_shape_coeffs (const Elem * _elem,
                                FEFamily family,
                                const std::vector<Real> & JxW,
                                const std::vector<std::vector<Real>> & phi_vals,
                                DenseMatrix<Real> & dual_coeff)
{
  const unsigned int sz=phi_vals.size();
  libmesh_error_msg_if(!sz, "ERROR: cannot compute dual shape coefficients with empty phi values");

  //compute dual basis coefficient (dual_coeff)
  dual_coeff.resize(sz, sz);
  DenseMatrix<Real> A_storage(sz, sz), D(sz, sz);
  DenseMatrix<Real> * A = &A_storage;

  for (const auto i : index_range(phi_vals))
    for (const auto qp : index_range(phi_vals[i]))
    {
      D(i,i) += JxW[qp]*phi_vals[i][qp];
      for (const auto j : index_range(phi_vals))
        (*A)(i,j) += JxW[qp]*phi_vals[i][qp]*phi_vals[j][qp];
    }

  // (The QUAD8/TRI6 locally quadratic transform of fe_base.C, verbatim.)
  if (_elem && (_elem->type() == TRI6 || _elem->type() == QUAD8) &&
      family == LAGRANGE && sz == _elem->n_nodes())
    {
      const Real alpha = Real(1)/5;
      for (const auto m : make_range(_elem->n_vertices(), sz))
        for (const auto v : make_range(_elem->n_second_order_adjacent_vertices(m)))
          {
            const auto vertex = _elem->second_order_adjacent_vertex(m, v);
            D(vertex, vertex) += alpha*D(m,m);
            D(vertex, m)      -= alpha*D(m,m);
          }
    }

  // dual_coeff = A^-1*D
  for (const auto j : index_range(phi_vals))
  {
    DenseVector<Real> Dcol(sz), coeffcol(sz);
    for (const auto i : index_range(phi_vals))
      Dcol(i) = D(i, j);
    __attribute__((tessera_guarantees("SPD(A)")));
    A->lu_solve(Dcol, coeffcol);

    for (const auto row : index_range(phi_vals))
      dual_coeff(row, j)=coeffcol(row);
  }
}
