// How much speedup is left in the ExaConstit deformation-gradient kernel after
// the Invert rewrite, and where does it come from?
//
// The kernel calls three MFEM routines per quadrature point, and with
// MFEM_USE_LAPACK enabled *all three* dispatch to LAPACK/BLAS for matrices that
// are 3x3 or 8x3:
//
//   DenseMatrix::Invert()  -> dgetrf + dgetri, plus two heap allocations and a
//                             workspace-size query        (densemat.cpp:674)
//   MultAtB(PMatI, DS, .)  -> dgemm on (8x3)^T * (8x3)    (densemat.cpp:3105)
//   Mult(f_end, ., f_incr) -> dgemm on (3x3) * (3x3)      (densemat.cpp:2477)
//
// In every case MFEM already ships a small-matrix fast path -- CalcInverse,
// kernels::Mult, kernels::MultAtB -- and uses it only when built *without*
// LAPACK. So the LAPACK build is a pessimization at element scale, and the same
// rewrite shape applies three times over.
//
// This measures each step of that, to separate what the Invert rewrite already
// bought from what a gemm rewrite would add.
//
// ../build.sh builds it with g++ only (build/mfem_kernel_headroom_gxx). g++
// is the arm that matters here: this benchmark measures LAPACK
// against MFEM's own small-matrix kernels by hand, with no tessera annotation
// involved, so the rcbase and annotated arms would only add compiler variance
// to a comparison that is already internally controlled.

// Only densemat.hpp, not the umbrella mfem.hpp -- see the note in
// mfem_defgrad_kernel.cpp. The latter cannot be compiled with -fno-exceptions.
//
// linalg/kernels.hpp is NOT included either, for the same reason at one remove:
// it pulls in tlayout.hpp -> fespace.hpp -> mesh.hpp -> general/zstr.hpp, which
// uses throw/try. That is fine under g++ but hard-errors under reactant-clang's
// required -fno-exceptions, so including it would restrict this file to the
// baseline arm. The two kernels this benchmark needs are reproduced below
// instead.
#include "linalg/densemat.hpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <sys/time.h>

using namespace mfem;

static const int dim   = 3;
static const int dof   = 8;
static const int nqpts = 8;
static const int vdim  = dim * dim;
static const int vdim2 = dof * dim;

enum Mode { BASELINE = 0, INVERT_ONLY = 1, INVERT_AND_GEMM = 2 };

static double now_seconds(void)
{
   struct timeval tv;
   gettimeofday(&tv, NULL);
   return tv.tv_sec + tv.tv_usec / 1000000.0;
}

// Allocation-free in-place inverse for n <= 3. Mirrors CalcInverseInPlace in
// tessera_mfem_dense_rules.hpp, including its unconditional singular check -- see
// the long comment there for why that check is not MFEM_DEBUG-only. Kept here
// so the INVERT_ONLY arm below measures the same code the rewrite actually
// produces, guard included, rather than a cheaper version of it.
static inline void CalcInverseInPlaceLocal(DenseMatrix &a)
{
   const real_t det = a.Det();
   if (!(std::abs(det) > 0.0) || !std::isfinite(det))
   {
      mfem_error("CalcInverseInPlaceLocal(): singular matrix");
   }

   real_t buf[9];
   DenseMatrix tmp(buf, a.Height(), a.Width());
   CalcInverse(a, tmp);
   const int n = a.Height() * a.Width();
   real_t *d = a.Data();
   for (int i = 0; i < n; ++i) { d[i] = buf[i]; }
}

// The two kernels the gemm rewrite would use, copied verbatim from
// linalg/kernels.hpp (mfem::kernels::AddMult and mfem::kernels::AddMultAtB, the
// three-argument form) rather than included -- see the include note above.
// Copied, not reimplemented, on purpose: what this benchmark claims to measure
// is what MFEM's own non-LAPACK fallback costs, so any hand-tuning here would
// measure something MFEM would not actually do. Kept in a local namespace so
// there is no chance of silently binding to mfem::kernels instead.
namespace local_kernels
{

inline void AddMult(const int Aheight, const int Awidth, const int Bwidth,
                    const real_t *Bdata, const real_t *Cdata, real_t *Adata,
                    const real_t alpha, const real_t beta)
{
   const int ah_x_aw = Aheight * Awidth;
   if (beta == 0.0)
   {
      for (int i = 0; i < ah_x_aw; i++) { Adata[i] = 0.0; }
   }
   else if (beta != 1.0)
   {
      for (int i = 0; i < ah_x_aw; i++) { Adata[i] *= beta; }
   }
   for (int j = 0; j < Awidth; j++)
   {
      for (int k = 0; k < Bwidth; k++)
      {
         const real_t val = alpha * Cdata[k+j*Bwidth];
         for (int i = 0; i < Aheight; i++)
         {
            Adata[i+j*Aheight] += val * Bdata[i+k*Aheight];
         }
      }
   }
}

inline void Mult(const int Aheight, const int Awidth, const int Bwidth,
                 const real_t *Bdata, const real_t *Cdata, real_t *Adata)
{
   AddMult(Aheight, Awidth, Bwidth, Bdata, Cdata, Adata, 1.0, 0.0);
}

inline void AddMultAtB(const int Aheight, const int Awidth, const int Bwidth,
                       const real_t *Adata, const real_t *Bdata,
                       real_t *AtBdata)
{
   real_t *c = AtBdata;
   for (int i = 0; i < Bwidth; ++i)
   {
      for (int j = 0; j < Awidth; ++j)
      {
         real_t val = 0.0;
         for (int k = 0; k < Aheight; ++k)
         {
            val += Adata[j * Aheight + k] * Bdata[i * Aheight + k];
         }
         *c += val;
         c++;
      }
   }
}

inline void MultAtB(const int Aheight, const int Awidth, const int Bwidth,
                    const real_t *Adata, const real_t *Bdata, real_t *AtBdata)
{
   // kernels::MultAtB reaches this through the alpha/beta overload with
   // beta = 0, which zeroes AtBdata before accumulating. The three-argument
   // AddMultAtB above does not zero, so do it here -- without this the
   // INVERT_AND_GEMM arm accumulates into f_end across passes and diverges
   // from the other two arms' checksum.
   const int aw_x_bw = Awidth * Bwidth;
   for (int i = 0; i < aw_x_bw; i++) { AtBdata[i] = 0.0; }
   AddMultAtB(Aheight, Awidth, Bwidth, Adata, Bdata, AtBdata);
}

} // namespace local_kernels

// Small-matrix replacements for the two gemm calls, using the same kernels
// MFEM itself falls back to in a non-LAPACK build. Argument order follows
// densemat.cpp's own #else branches exactly.
static inline void MultSmall(const DenseMatrix &b, const DenseMatrix &c,
                             DenseMatrix &a)
{
   local_kernels::Mult(a.Height(), a.Width(), b.Width(),
                       b.Data(), c.Data(), a.Data());
}

static inline void MultAtBSmall(const DenseMatrix &A, const DenseMatrix &B,
                                DenseMatrix &AtB)
{
   local_kernels::MultAtB(A.Height(), A.Width(), B.Width(),
                          A.Data(), B.Data(), AtB.Data());
}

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

template <int MODE>
static void run_kernel(real_t *int_data, real_t *end_data, real_t *incr_data,
                       real_t *ds_data, real_t *elx_data, int ne)
{
   DenseMatrix f_end, f_beg, f_incr, DS, PMatI;
   DenseMatrix f_beg_invr(dim, dim);

   for (int i = 0; i < ne; ++i)
   {
      PMatI.UseExternalData(elx_data + (size_t) i * dof * dim, dof, dim);

      for (int j = 0; j < nqpts; ++j)
      {
         const size_t offset  = ((size_t) i * nqpts * vdim)  + (size_t) j * vdim;
         const size_t offset2 = ((size_t) i * nqpts * vdim2) + (size_t) j * vdim2;

         f_end.UseExternalData(end_data + offset, dim, dim);
         f_beg.UseExternalData(int_data + offset, dim, dim);
         f_incr.UseExternalData(incr_data + offset, dim, dim);
         DS.UseExternalData(ds_data + offset2, dof, dim);

         f_beg_invr = f_beg;

         if (MODE == BASELINE) { f_beg_invr.Invert(); }
         else                  { CalcInverseInPlaceLocal(f_beg_invr); }

         if (MODE == INVERT_AND_GEMM)
         {
            MultAtBSmall(PMatI, DS, f_end);
            MultSmall(f_end, f_beg_invr, f_incr);
         }
         else
         {
            MultAtB(PMatI, DS, f_end);
            Mult(f_end, f_beg_invr, f_incr);
         }
      }
   }
}

template <int MODE>
static double timed(const char *label, real_t *int_data, real_t *end_data,
                    real_t *incr_data, real_t *ds_data, real_t *elx_data,
                    int ne, int passes)
{
   run_kernel<MODE>(int_data, end_data, incr_data, ds_data, elx_data, ne);

   double t0 = now_seconds();
   for (int p = 0; p < passes; ++p)
   {
      run_kernel<MODE>(int_data, end_data, incr_data, ds_data, elx_data, ne);
   }
   double t1 = now_seconds();

   double checksum = 0.0;
   const size_t n = (size_t) ne * nqpts * vdim;
   for (size_t k = 0; k < n; ++k) { checksum += incr_data[k]; }

   const double total = (double) ne * nqpts * passes;
   printf("%-28s elapsed=%.4f s  ns_per_qpt=%7.1f  checksum=%.12g\n",
          label, t1 - t0, (t1 - t0) * 1e9 / total, checksum);
   return t1 - t0;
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
   printf("elements=%d qpts=%zu passes=%d\n\n", ne, nq, passes);

   double t_base = timed<BASELINE>       ("baseline (all LAPACK)",
                                          int_data, end_data, incr_data,
                                          ds_data, elx_data, ne, passes);
   double t_inv  = timed<INVERT_ONLY>    ("+ Invert rewrite",
                                          int_data, end_data, incr_data,
                                          ds_data, elx_data, ne, passes);
   double t_both = timed<INVERT_AND_GEMM>("+ Invert and gemm rewrites",
                                          int_data, end_data, incr_data,
                                          ds_data, elx_data, ne, passes);

   printf("\nInvert rewrite alone      : %.2fx\n", t_base / t_inv);
   printf("Invert + gemm rewrites    : %.2fx\n", t_base / t_both);
   printf("additional from gemm      : %.2fx\n", t_inv / t_both);

   delete[] elx_data;
   delete[] ds_data;
   delete[] incr_data;
   delete[] end_data;
   delete[] int_data;
   return 0;
}
