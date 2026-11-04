// Kernel benchmark for the optimization:
//   mfem.invert(x) -> mfem.calc_inverse_inplace(x)
//
// This is the incremental-deformation-gradient loop as it appears in
// ExaConstit, with the finite-element scaffolding removed. The original:
//
//     for (int i = 0; i < ne; ++i) {
//         const int ge = l2g[i];
//         loc_fes->GetElementVDofs(ge, vdofs);
//         x_gf.GetSubVector(vdofs, el_x);
//         for (int j = 0; j < nqpts; ++j) {
//             int offset  = (i * nqpts * vdim)  + (j * vdim);
//             int offset2 = (i * nqpts * vdim2) + (j * vdim2);
//             f_end.UseExternalData(end_data + offset, dim, dim);
//             f_beg.UseExternalData(int_data + offset, dim, dim);
//             f_incr.UseExternalData(incr_data + offset, dim, dim);
//             DS.UseExternalData(ds_data + offset2, dof, dim);
//
//             f_beg_invr = f_beg;
//             f_beg_invr.Invert();
//             MultAtB(PMatI, DS, f_end);
//             Mult(f_end, f_beg_invr, f_incr);
//         }
//     }
//
// GetElementVDofs and GetSubVector are dropped -- they populate PMatI, which is
// synthesized here instead. Everything from the UseExternalData views inward is
// unchanged, including the memory layout and access pattern, because that is
// what determines whether the rewrite fires and what it is worth.
//
// Why this exists separately from mfem_invert_gate.cpp: that one measures the
// inversion in isolation and reports ~19x, with the same nine doubles resident
// in L1 for the whole run. This one puts the inversion back among the work that
// actually surrounds it -- two matrix products per quadrature point, and a
// streaming walk over ~70 MB of quadrature data. The end-to-end number will be
// lower, and it is the honest one to quote for the application.
//
// Build with build_mfem_tessera_bench.sh, which takes the arm as its second
// argument:
//
//   ./build_mfem_tessera_bench.sh mfem_defgrad_kernel.cpp baseline    -> kernel_base
//   ./build_mfem_tessera_bench.sh mfem_defgrad_kernel.cpp rcbase      -> kernel_rcbase
//   ./build_mfem_tessera_bench.sh mfem_defgrad_kernel.cpp annotated   -> kernel_annot
//
// baseline is g++. annotated is reactant-clang with the annotation defines.
// rcbase is reactant-clang WITHOUT them, and it is not optional if you intend
// to quote a speedup: baseline-vs-annotated bundles every codegen difference
// between two compilers into a number you would be attributing to the rewrite.
// The rewrite's contribution is rcbase-vs-annotated.
//
// Unlike the MPFR benchmarks, there is no library rebuild. MFEM's annotation is
// on DenseMatrix::Invert() in linalg/densemat.hpp, a header this file includes,
// so the attribute attaches when this TU is compiled and the rewritten call
// site is here rather than in libmfem.a. A stock library links unchanged.
//
// The script also compiles and links tessera_wrappers.cpp, which
// tessera_optimizations.hpp requires. EMIT_IR=1 additionally dumps a .ll, which
// is how you check what the rewrite did:
//
//   grep -c "DenseMatrix6InvertEv" kernel_annot.ll     # expect 0 -- all rewritten
//   nm -C tessera_wrappers_annot.o | grep Invert       # expect U -- fallback intact

// Only densemat.hpp, not the umbrella mfem.hpp. The latter unconditionally
// pulls in general/zstr.hpp, which uses throw/try and therefore cannot be
// compiled with -fno-exceptions -- which reactant-clang requires, since the
// raising passes reject the llvm.invoke terminators that exception handling
// generates. densemat.hpp only needs config.hpp, globals.hpp and matrix.hpp,
// none of which use exceptions, and it is all this kernel touches.
#include "linalg/densemat.hpp"

// Supplies both the rewrite rule and CalcInverseInPlace, the helper it
// rewrites onto. Deliberately not defined here: the fallback inside that
// helper needs care to avoid being rewritten into a call to itself, and that
// belongs in one shared place rather than in every kernel.
#include "tessera_optimizations.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <sys/time.h>

using namespace mfem;

// Element and quadrature shape: hex8 with 2x2x2 Gauss points, 3D.
static const int dim   = 3;
static const int dof   = 8;
static const int nqpts = 8;
static const int vdim  = dim * dim;   // 9  -- one deformation gradient per qpt
static const int vdim2 = dof * dim;   // 24 -- one DS block per qpt

static double now_seconds(void)
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Deformation gradients near identity, which is what they are early in a
// quasi-static load step. Perturbed per quadrature point so the data is not
// uniform, and kept well away from singular so neither arm hits a degenerate
// matrix partway through.
static void init_data(real_t *int_data, real_t *ds_data, real_t *elx_data,
                      int ne)
{
   for (int q = 0; q < ne * nqpts; ++q)
   {
      real_t *f = int_data + (size_t) q * vdim;
      const real_t e = 0.05 * std::sin(0.001 * q);
      f[0] = 1.0 + e;   f[1] = 0.1 * e;   f[2] = 0.0;
      f[3] = 0.05 * e;  f[4] = 1.0 - e;   f[5] = 0.02 * e;
      f[6] = 0.0;       f[7] = 0.03 * e;  f[8] = 1.0 + 0.5 * e;
   }

   for (size_t k = 0; k < (size_t) ne * nqpts * vdim2; ++k)
   {
      ds_data[k] = 0.25 * std::cos(0.0007 * (double) k);
   }

   for (size_t k = 0; k < (size_t) ne * dof * dim; ++k)
   {
      elx_data[k] = 0.5 + 0.1 * std::sin(0.0013 * (double) k);
   }
}

// The extracted loop. Structure and memory layout follow the original exactly;
// only the two finite-element calls that populate PMatI are replaced by a view
// into pre-built element data.
static void run_kernel(real_t *int_data, real_t *end_data, real_t *incr_data,
                       real_t *ds_data, real_t *elx_data, int ne)
{
   DenseMatrix f_end, f_beg, f_incr, DS, PMatI;
   DenseMatrix f_beg_invr(dim, dim);

   for (int i = 0; i < ne; ++i)
   {
      // Stands in for GetElementVDofs + GetSubVector, which in the original
      // gather this element's nodal values into el_x / PMatI.
      PMatI.UseExternalData(elx_data + (size_t) i * dof * dim, dof, dim);

      for (int j = 0; j < nqpts; ++j)
      {
         const size_t offset  = ((size_t) i * nqpts * vdim)  + (size_t) j * vdim;
         const size_t offset2 = ((size_t) i * nqpts * vdim2) + (size_t) j * vdim2;

         f_end.UseExternalData(end_data + offset, dim, dim);
         f_beg.UseExternalData(int_data + offset, dim, dim);
         f_incr.UseExternalData(incr_data + offset, dim, dim);
         DS.UseExternalData(ds_data + offset2, dof, dim);

         // Get the inverse of the beginning time step def. grad
         f_beg_invr = f_beg;
         f_beg_invr.Invert();

         // Find the end time step def. grad
         MultAtB(PMatI, DS, f_end);

         // Our incremental def. grad is now
         Mult(f_end, f_beg_invr, f_incr);
      }
   }
}

int main(int argc, char *argv[])
{
   const int ne     = (argc > 1) ? atoi(argv[1]) : 20000;
   const int passes = (argc > 2) ? atoi(argv[2]) : 10;

   const size_t nq = (size_t) ne * nqpts;
   real_t *int_data  = new real_t[nq * vdim];
   real_t *end_data  = new real_t[nq * vdim];
   real_t *incr_data = new real_t[nq * vdim];
   real_t *ds_data   = new real_t[nq * vdim2];
   real_t *elx_data  = new real_t[(size_t) ne * dof * dim];

   init_data(int_data, ds_data, elx_data, ne);

   const double mb = (double) (3 * nq * vdim + nq * vdim2 +
                               (size_t) ne * dof * dim) * sizeof(real_t) / 1e6;
   printf("elements=%d qpts=%zu working_set=%.1f MB passes=%d\n",
          ne, nq, mb, passes);

   // One untimed pass so neither arm pays first-touch page faults.
   run_kernel(int_data, end_data, incr_data, ds_data, elx_data, ne);

   double t0 = now_seconds();
   for (int p = 0; p < passes; ++p)
   {
      run_kernel(int_data, end_data, incr_data, ds_data, elx_data, ne);
   }
   double t1 = now_seconds();

   // Consume the output so the loop cannot be optimized away.
   double checksum = 0.0;
   for (size_t k = 0; k < nq * vdim; ++k) { checksum += incr_data[k]; }

   const double total_qpts = (double) nq * passes;
   printf("elapsed=%.4f s  ns_per_qpt=%.1f  checksum=%.12g\n",
          t1 - t0, (t1 - t0) * 1e9 / total_qpts, checksum);

   // Keeps CalcInverseInPlace alive so the rewrite has a tessera.define to
   // retarget onto -- the same reason mpfr_mul_sqr_bench.c forces mpfr_sqr's
   // declaration into its translation unit. Never executed.
   if (argc < 0)
   {
      DenseMatrix dead(dim, dim);
      CalcInverseInPlace(dead);
   }

   delete[] elx_data;
   delete[] ds_data;
   delete[] incr_data;
   delete[] end_data;
   delete[] int_data;
   return 0;
}
