// Benchmark of the guarded MFEM rules in ../mfem-dense-matrix/src/tessera_mfem_dense_rules.hpp
// on ExaConstit itself: not a copy of the deformation-gradient loop, but
// ExaConstit's own AbaqusUmatModel, built from ExaConstit's own
// SimulationState, with its member functions called as ExaConstit calls them.
//
// What differs between arms is only how models/mechanics_umat.cpp -- ExaConstit's
// source file, unmodified -- is compiled (see ../build.sh). This
// driver and the rest of ExaConstit (libexaconstit.a) are built once with g++
// and shared by every arm.
//
// Two things are timed, per call, over every quadrature point of the mesh:
//
//   CalcIncrEndDefGrad(x)   the loop that holds the rewritten calls: per
//                           quadrature point, f_beg_invr.Invert(),
//                           MultAtB(PMatI, DS, f_end), Mult(f_end, f_beg_invr,
//                           f_incr) (mechanics_umat.cpp:176).
//
//   ModelSetup(...)         the whole UMAT material step it is part of
//                           (mechanics_umat.cpp:346): CalcIncrEndDefGrad, then
//                           per quadrature point a polar decomposition and two
//                           Eulerian strains (more rewritten MultAtB calls,
//                           from utilities/strain_measures.hpp and
//                           CalcEulerianStrainIncr), the UMAT call and the
//                           writes of stress and tangent. The UMAT is
//                           ExaConstit's own test UMAT (src/umats/umat.cxx),
//                           which only fills constants, so this measures
//                           everything ExaConstit does around a material model
//                           and nothing of one: a real UMAT's cost would be
//                           added to both arms.
//
//   ./exa_defgrad_bench_<arm> <options.toml> [seconds per measurement]
//   ./exa_defgrad_bench_<arm> <options.toml> verify
//
// The verify form prints checksums of everything the rewritten code computes
// -- the incremental and end-of-step deformation gradients, and the strains
// from CalcEulerianStrainIncr, CalcLagrangianStrainIncr and
// CalcLogStrainIncrement at every quadrature point -- in full, for the run
// script to compare across arms.

#include "mfem.hpp"
#include "models/mechanics_umat.hpp"
#include "options/option_parser_v2.hpp"
#include "sim_state/simulation_state.hpp"
#include "utilities/unified_logger.hpp"

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{

// The working-space quadrature functions, and the steps of ModelSetup timed and
// checked on their own, are protected. This makes them reachable and adds
// nothing else: the calls below go to AbaqusUmatModel's own definitions.
struct Model : AbaqusUmatModel
{
   using AbaqusUmatModel::AbaqusUmatModel;
   using AbaqusUmatModel::CalcIncrEndDefGrad;
   using AbaqusUmatModel::CalcEulerianStrainIncr;
   using AbaqusUmatModel::CalcLagrangianStrainIncr;
   using AbaqusUmatModel::CalcLogStrainIncrement;
   const mfem::expt::PartialQuadratureFunction &Incr() const { return *incr_def_grad; }
   const mfem::expt::PartialQuadratureFunction &End() const { return *end_def_grad; }
};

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

double sum(const mfem::Vector &v)
{
   const double *d = v.HostRead();
   double s = 0;
   for (int i = 0; i < v.Size(); ++i) { s += d[i]; }
   return s;
}

} // namespace

// Everything ExaConstit builds is destroyed on return, before MPI_Finalize:
// SimulationState's parallel mesh frees communicators in its destructor.
int run(int argc, char *argv[])
{
   if (argc < 2)
   {
      std::fprintf(stderr, "usage: %s options.toml [seconds|verify]\n", argv[0]);
      return 1;
   }
   const bool verify = argc > 2 && std::string(argv[2]) == "verify";
   const double seconds = (argc > 2 && !verify) ? std::atof(argv[2]) : 1.0;

   int nprocs;
   MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
   if (nprocs != 1)
   {
      std::fprintf(stderr, "run on one rank\n");
      return 1;
   }

   // As mechanics_driver.cpp sets up a run, up to the SimulationState. The
   // logger has to be initialized: ModelSetup captures output to a per-region
   // log file on every call.
   ExaOptions options;
   options.parse_options(argv[1], 0);
   exaconstit::UnifiedLogger::get_instance().initialize(options);
   mfem::Device device;
   device.Configure("cpu");
   auto sim_state = std::make_shared<SimulationState>(options);

   // As mechanics_multi_model.cpp's CreateMaterialModel builds the model for
   // a UMAT region.
   const MaterialOptions &mat = options.materials[0];
   const UmatOptions &umat = mat.model.umat.value();
   // stringToLoadStrategy is local to mechanics_multi_model.cpp; make_options.sh
   // always asks for the one strategy this maps.
   if (umat.load_strategy != "persistent")
   {
      std::fprintf(stderr, "expected load_strategy = \"persistent\"\n");
      return 1;
   }
   Model model(mat.region_id - 1, mat.state_vars.num_vars, sim_state,
               umat.library_path, exaconstit::LoadStrategy::PERSISTENT,
               umat.function_name);

   auto x = sim_state->GetCurrentCoords();
   auto def_grad0 = model.GetDefGrad0();
   const auto *qspace = def_grad0->GetPartialSpaceShared().get();
   const int ne = qspace->GetNE();
   const int nqpts = qspace->GetIntRule(0).GetNPoints();
   const int vdim = def_grad0->GetVDim();

   // Give the step something to compute. The mesh is left where it starts
   // except for a small smooth displacement, as after a load increment, and
   // the beginning-of-step deformation gradient is a smooth field near the
   // identity, as early in a quasi-static run -- well away from singular, so
   // every arm stays on the same paths throughout.
   {
      double *xd = x->HostReadWrite();
      const double h = options.mesh.mxyz[0] / options.mesh.nxyz[0];
      for (int i = 0; i < x->Size(); ++i) { xd[i] += 0.02 * h * std::sin(0.37 * i); }

      double *f = def_grad0->HostReadWrite();
      for (int q = 0; q < ne * nqpts; ++q)
      {
         double *g = f + (size_t) q * vdim;
         const double e = 0.05 * std::sin(0.001 * q);
         g[0] = 1.0 + e;   g[3] = 0.1 * e;   g[6] = 0.0;
         g[1] = 0.05 * e;  g[4] = 1.0 - e;   g[7] = 0.02 * e;
         g[2] = 0.0;       g[5] = 0.03 * e;  g[8] = 1.0 + 0.5 * e;
      }
   }

   // ModelSetup's element jacobians, in the layout it reads them in
   // (space_dim, space_dim, nqpts, nelems; first index fastest). They only feed
   // the characteristic element length passed to the UMAT.
   auto mesh = sim_state->GetMesh();
   const int dim = mesh->Dimension();
   const auto *geom = mesh->GetGeometricFactors(qspace->GetIntRule(0),
                                                mfem::GeometricFactors::JACOBIANS);
   const double *gj = geom->J.HostRead();
   mfem::Vector jacobian(dim * dim * nqpts * ne), unused(1);
   for (int e = 0; e < ne; ++e)
      for (int q = 0; q < nqpts; ++q)
         for (int j = 0; j < dim; ++j)
            for (int i = 0; i < dim; ++i)
            {
               jacobian[i + dim * (j + dim * (q + nqpts * e))] =
                  gj[q + nqpts * (i + dim * (j + dim * e))];
            }
   const int nnodes = sim_state->GetMeshParFiniteElementSpace()->GetFE(0)->GetDof();

   if (verify)
   {
      model.CalcIncrEndDefGrad(*x);
      std::printf("incr_def_grad %.17e\n", sum(model.Incr()));
      std::printf("end_def_grad  %.17e\n", sum(model.End()));

      // The strain routines, at every quadrature point, on the increment just
      // computed. CalcLogStrainIncrement is not on ExaConstit's UMAT path (only
      // CalcEulerianStrainIncr is called), but it holds MultABt(F_hat, F_hat, .)
      double eul = 0, lag = 0, lg = 0;
      const double *incr = model.Incr().HostRead();
      mfem::DenseMatrix F, dE(3);
      for (int q = 0; q < ne * nqpts; ++q)
      {
         F.UseExternalData(const_cast<double *>(incr) + (size_t) q * vdim, 3, 3);
         model.CalcEulerianStrainIncr(dE, F);   eul += dE.Weight() + dE(0, 1);
         model.CalcLagrangianStrainIncr(dE, F); lag += dE.Weight() + dE(0, 1);
         model.CalcLogStrainIncrement(dE, F);   lg += dE.Weight() + dE(0, 1);
      }
      std::printf("eulerian      %.17e\nlagrangian    %.17e\nlog           %.17e\n",
                  eul, lag, lg);

      model.ModelSetup(nqpts, ne, dim, nnodes, jacobian, unused, unused);
      std::printf("setup incr    %.17e\n", sum(model.Incr()));
      return 0;
   }

   const double qp = (double) ne * nqpts;
   const double defgrad_ns = time_ns(seconds, [&] { model.CalcIncrEndDefGrad(*x); });
   const double setup_ns = time_ns(seconds, [&] {
      model.ModelSetup(nqpts, ne, dim, nnodes, jacobian, unused, unused);
   });
   // elements, quadrature points, then ns per quadrature point for each.
   std::printf("%d %d %.3f %.3f\n", ne, ne * nqpts, defgrad_ns / qp, setup_ns / qp);
   return 0;
}

int main(int argc, char *argv[])
{
   MPI_Init(&argc, &argv);
   const int rc = run(argc, argv);
   MPI_Finalize();
   return rc;
}
