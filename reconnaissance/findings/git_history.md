# G: git history — hand-applied, fact-justified PETSc/SLEPc call rewrites

Scope: commits in PETSc-using C/C++ codes (and PETSc/SLEPc themselves) where a person changed which
library routine or option is called, and justified it with a fact about the problem. Each one is meant to
become a demo: revert the commit, state one fact, check that Tessera derives the same change, and time it
with the repo's own test or demo.

The ranking is **reproducibility × strength of evidence**. Two of these were built and run on this machine
against Debian PETSc 3.19.6 (G1, G4). The others were read from the history only.

Author labels: name (role). "AI-assisted" marks a commit whose trailer says `Co-Authored-By: Claude ...`.

Clones: bare full-history clones are in `scratchpad/clones/*.git`. PETSc history comes from
`/mnt2/jessicacotturone21/petsc` and deal.II from `/mnt2/jessicacotturone21/dealii`. Nothing under /mnt2 was
modified.

---

## Ranked summary

| # | Repo / commit | Rewrite (Tessera form) | Evidence | Reproducible here? |
|---|---|---|---|---|
| **G1** | FEniCS DOLFIN `7af18fc02e` (2014) | `if symmetric(A) && SPD(P): KrylovSolver("tfqmr",pc) -> KrylovSolver("minres",pc)` | Commit quotes TFQMR 54 s -> MINRES 38 s. **Measured here: KSPSolve 2.10x, whole demo 1.59x** | **Yes, built and timed.** Ubuntu's legacy DOLFIN 2019.2 is built against PETSc 3.19. |
| **G2** | Ratel `b889ea62` (2022, Jed Brown) and `16878f80`/`b47acd9e` (2024) | `if SPD(A): KSPSetOperators(ksp,A,P) -> set MAT_SPD(+ETERNAL); KSPSetOperators(...)`. PETSc then picks CG for the Chebyshev and GAMG eigenvalue estimates. | Messages: "Set SPD property so eigenvalue estimates will use CG instead of GMRES". A later hand-coded `KSPSetType(ksp_est,KSPCG)` was reverted "as redundant". | Medium-hard: Ratel v0.2.1 plus libCEED ~v0.11 against PETSc 3.19. Not built. |
| **G3** | PyLith `4ea6c91cf` (2023, Brad Aagaard) | `if constant_operator(snes): SNESSetType(snes,KSPONLY) -> ...; SNESSetLagJacobian(snes,-2)` | "avoid reassembling Jacobian" for every Green's-function impulse. No number quoted. | Hard: PyLith 4 needs its own PETSc branch and a Python stack. |
| **G4** | PETSc snes ex56: `9097086b2ec` (2020, R.T. Mills) and `0e75e42f1ce` (2020, M. Adams) | `if SPD(A): SNESSetJacobian(snes,A,P,..) -> MatSetOption(A,MAT_SYMMETRIC/SPD[+ETERNAL]); SNESSetJacobian(...)` | The commit removed `-pc_gamg_esteig_ksp_type cg` from the test arguments because MAT_SPD now selects CG. **Measured here: no speedup (±0.3%).** | **Yes, built and timed.** Debian ships ex56.c. The effect is negligible. |
| G5 | MOOSE `0bdea4610d` (2026, G. Giudicelli, AI-assisted) | `if slowly_varying(A): solver.solve(A,A,x,b) -> solver.reuse_preconditioner(true); solver.solve(...)` | ~28% solve time quoted (together with an input-file change to SOR) | Hard (MOOSE against PETSc 3.19). This is a heuristic, not an exact fact. |
| G6 | petsc4Foam `7bba69f` (2019, S. Bnà, CINECA) | `if symmetric(A): MatSetType(A,MATMPIAIJ) -> MatSetType(A,MATMPISBAIJ)` | "Use SBAIJ format for symmetric matrices" | Hard (needs OpenFOAM) |
| G7 | SLEPc `65909471c` (2022, S. Zampini) | `if SPD(A): BVOrthogonalize(BVMatMult(V,A,U)) -> BVCopy(V,U)` (nested) | Library-internal, message only | Medium-low (rebuild libslepc; the fact has to cross from the app into the library) |
| G8 | PETSc Tao pdipm `12d688e0898` (2020, R. Sundermann) | `if symmetric(K): PCSetType(pc,PCLU) -> PCSetType(pc,PCCHOLESKY)` | Message, but mixed with a reformulation of the KKT system | Medium-low |
| G9 | libCEED `53b04fa6` (2021, Jed Brown) | `if linear(op): SNESComputeJacobianDefaultColor(...) -> CeedOperatorLinearAssemble + MatSetValuesCOO` | Message only; the change spans several statements | Medium (libCEED builds against 3.19); weak as a single rule |
| G10 | openCARP `a4505260` (2026) | `if same_pattern(M,K): exact-preallocate+assemble(M) -> MatDuplicate(K,DO_NOT_COPY); assemble(M)` | Message only | Medium-hard |
| E1-E4 | Library-internal dispatch commits (PETSc 2004 ICC default, SLEPc ST Cholesky, PETSc 2010 MUMPS, PETSc 2020 Chebyshev CG) | Existence proofs that the libraries already apply these rules when told the fact | High | Not demos by themselves |
| C1-C4 | Wrong-fact reverts (DOLFIN, BOUT++, Ratel) | Cautionary: a fact was declared, turned out wrong or redundant, and was removed | High | Useful to motivate SPD-vs-symmetric precision and runtime guards |

Headline: **G1 is the best new demo.** It is a real commit with a quoted speedup, the demo builds today
against the local PETSc 3.19, and the measured gain (2.1x on KSPSolve) is larger than the one quoted in the
commit. G2 has the clearest human story (fact declared, explicit solver choice deleted as redundant), but it
costs a Ratel and libCEED build. G4 is the easiest to reproduce, but honestly it shows no speedup on one
rank.

---

## G1 — DOLFIN Stokes demo: TFQMR -> MINRES for a symmetric-indefinite system (built and measured)

- **Commit**: FEniCS/dolfin (history is inside FEniCS/dolfinx) `7af18fc02e` · 2014-01-21 · Jan Blechta
  (DOLFIN core developer).
- **Message (verbatim)**: "Improves performance of demo_stokes-iterative by switching from QMR to MINRES
  method. There is no need to use QMR for symmetric problem. Timings for serial python demo: TFQMR 54 sec,
  MINRES 38 sec including mesh generation and assembly."
- **Diff** (`demo/documented/stokes-iterative/cpp/main.cpp`, with the same change in the Python demo):
  ```diff
  -  KrylovSolver solver("tfqmr", "amg");
  +  KrylovSolver solver("minres", "amg");
  ```
  In DOLFIN 2019.2 the file reads (verified in `dolfin-doc`,
  `/usr/share/dolfin/demo/documented/stokes-iterative/cpp/main.cpp:90-94,143`):
  ```cpp
  if (has_krylov_solver_method("minres")) krylov_method = "minres";
  else if (has_krylov_solver_method("tfqmr")) krylov_method = "tfqmr";
  ...
  KrylovSolver solver(krylov_method, "amg");   // :143
  solver.set_operators(A, P);  solver.solve(*w.vector(), b);
  ```
- **Fact**: A is the Stokes saddle-point matrix [[K, Bᵀ],[B, 0]]. It is **symmetric indefinite**, because
  it is assembled with `assemble_system`, which applies the Dirichlet conditions symmetrically. P is the
  block-diagonal preconditioner form (vector Laplacian ⊕ pressure mass matrix), which is **SPD**. MINRES
  needs exactly symmetric(A) and SPD(P). TFQMR is a general non-symmetric method that costs 2 matvecs and
  2 PC applies per iteration. Both facts must be declared: they come from the variational forms, and no
  runtime check at this size can establish them.
- **Tessera rule** (C++ call site):
  ```
  if symmetric(A) && SPD(P),
    dolfin.krylov_set_operators(dolfin.krylov_new(s:val=out, "tfqmr", pc), A, P)
      -> dolfin.krylov_set_operators(dolfin.krylov_new(s:val=out, "minres", pc), A, P)
  ```
  PETSc-level equivalent: `if symmetric(A) && SPD(P): KSPSetType(ksp, KSPTFQMR) -> KSPSetType(ksp, KSPMINRES)`.
  *Tessera capability check needed*: the rule matches a C++ constructor with a string-literal
  (`std::string`) operand. If that is not supported, the fallback is a 3-line free-function shim
  (`make_krylov(method, pc)`), but then the demo source is no longer byte-identical.
- **Reproduction (done)**: `apt-get download libdolfin2019.2gcc13t64 libdolfin-dev libdolfin-dev-common
  dolfin-doc python3-ffc libslepc-real3.19t64 libslepc-real3.19-dev libparpack2t64 libarpack2t64`, then
  `dpkg -x` into `scratchpad/debs/root`. No root is needed. `dolfin-doc` ships the demo *with the FFC-generated
  headers* (Stokes.h, StokesPreconditioner.h), so no form compiler has to run.
  Build: `mpicxx -O2 -std=c++17 -fpermissive -DHAS_PETSC -DHAS_SLEPC -DHAS_MPI -DHAS_HDF5 -DHAS_SCOTCH
  -DHAS_UMFPACK -DHAS_CHOLMOD -DHAS_ZLIB`, with includes for dolfin, `ffc/backends/ufc`, PETSc 3.19, SLEPc,
  eigen3 and hdf5/openmpi, linked against `-ldolfin -lpetsc_real -lboost_timer -lboost_filesystem`; run
  with `LD_LIBRARY_PATH` pointing at the extracted libs. Build dir: `scratchpad/g_stokes/` (`main` = MINRES,
  `main_tfqmr` = the reverted variant, made by sed; raw output in `run.txt`). Solver options go in
  `PETSC_OPTIONS`, because DOLFIN initialises PETSc without argv.
- **Measured** (16³ hex mesh, P2-P1 Taylor-Hood, AMG = hypre; one core, pinned; 3 interleaved rounds, medians):

  | variant | iterations | KSPSolve (s) | wall (s) | ‖w‖ |
  |---|---|---|---|---|
  | TFQMR (reverted) | 58 | 19.97 (19.76 / 19.97 / 22.50) | 28.05 | 167.709 |
  | MINRES (commit) | 55 | 9.52 (9.44 / 9.51 / 9.52) | 17.61 | 167.727 |
  | **speedup** | | **2.10x** | **1.59x** | |

  MatMult calls fall from 1062 to 513, so the gain is half the operator and preconditioner work per
  iteration at about the same iteration count. **Caveat**: each method stops at rtol 1e-6 of its own
  residual norm. The solution norms agree to 1e-4 relative, so accuracy is not exactly equal (the same
  caveat as the bench_kspsolve result).
- Category G; confidence **High**; recurrence: the same "Krylov method chosen without using the operator's
  symmetry" mistake appears in DOLFIN's history below (see C2).

## G2 — Ratel: declare MAT_SPD so PETSc uses CG for the eigenvalue estimates (three-commit story)

- **Commits** (gitlab.com/micromorph/ratel; C, PETSc + libCEED; ratel.git in clones):
  1. `b889ea62` · 2022-02-23 · Jed Brown (PETSc/libCEED lead developer) — **"Set SPD property so eigenvalue
     estimates will use CG instead of GMRES"**. The diff *removes* a hand-written solver choice and replaces
     it with fact declarations at every point where a Jacobian is (re)built:
     ```diff
     -      ierr = KSPChebyshevEstEigGetKSP(ksp_smoother, &ksp_est); CHKERRQ(ierr);
     -      ierr = KSPSetType(ksp_est, KSPCG); CHKERRQ(ierr);
     +      ierr = MatSetOption(ratel->mat_jacobian[i], MAT_SPD, PETSC_TRUE);      // after MatCreateShell
     +      ierr = MatSetOption(ratel->mat_jacobian_coarse, MAT_SPD, PETSC_TRUE);  // after DMCreateMatrix
     +  ierr = MatSetOption(A, MAT_SPD, PETSC_TRUE);            // after MatSetValuesCOO
     +    ierr = MatSetOption(mat_jacobian[level], MAT_SPD, PETSC_TRUE); // after every MatAssemblyEnd
     +  ierr = MatSetOption(J_pre, MAT_SPD, PETSC_TRUE); ... MatSetOption(J, MAT_SPD, PETSC_TRUE);
     ```
     (src/ratel-fem.c and src/ratel-petsc-ops.c). In **v0.2.1** these are at
     `src/internal/ratel-petsc-ops.c:311,718,737,741` and `src/ratel-solver.c:1002,1067` (verified with
     `git show v0.2.1:...`).
  2. `16878f80` · 2024-06-12 · Jeremy L Thompson (libCEED/Ratel lead) — "pmg - use KSPCG for eig est if SPD".
     This added `if (ratel->is_spd) { KSPChebyshevEstEigGetKSP(...); KSPSetType(ksp_est, KSPCG); }` in
     `src/internal/ratel-pmg.c`.
  3. `b47acd9e` · 2024-06-13 · the same author — **"pmg - revert !861 as redundant"**: the MAT_SPD flag (set in
     `2a3a0804`, "pmg - coarse set SPD too": `MatSetOption(coarse, MAT_SPD, ratel->is_spd)`) already makes PETSc
     choose CG (`cheby.c:792`, `agg.c:727` in PETSc 3.19).
- **Tessera rule**:
  `if SPD(A), petsc.ksp_set_operators(ksp, A, P) -> petsc.ksp_set_operators_spdflag(ksp, A, P)`. The
  wrapper sets MAT_SPD and **MAT_SPD_ETERNAL** on A and P. It does not change the KSP type, because Ratel
  already picks CG for the outer solve. The fact can also enter through
  `tessera_guarantees("SPD(C) if SPD(op)")` on `MatCeedAssembleCOO`/`RatelMatSetValuesCOO`, so that the assembled
  coarse matrix inherits SPD from the libCEED operator.
- **Fact**: the Jacobian of the chosen hyperelastic material is SPD near equilibrium (Ratel tracks this as
  `ratel->is_spd`, derived from the material model; commit `a8483bfa` "Add support for materials and BCs to
  set non-SPDness"). In a fixed benchmark configuration the fact can be declared; in general it is a runtime
  property of the material.
- **Why it is a good story**: the original code re-stated the fact **six times**, once after each
  (re)assembly, because MAT_SPD was reset on assembly before PETSc 3.18 added `MAT_SPD_ETERNAL`. A person
  also hand-coded the solver choice the fact implies, and a later person deleted it as redundant. This is
  exactly "state one fact once; the library picks the fast path".
- **Benchmarkability**: Ratel's `examples/` (quasistatic elasticity, `-log_view`) and the yaml tests. The
  most plausible stack against PETSc 3.19 is Ratel **v0.2.1** (2023-01-12; README says "PETSc main", which
  was then ~3.18.3; uses the `PetscCall` style) plus libCEED ~v0.11. Build is medium-hard and not attempted.
  Expected speedup is **small**: G4 measured that CG versus GMRES for 10-iteration eigenvalue estimates is
  negligible on one rank. The value of G2 is the evidence, not the timing.
- Category G; confidence High (as evidence), Low (as a speedup demo).

## G3 — PyLith Green's functions: lag the Jacobian forever for a linear, impulse-independent operator

- **Commit**: geodynamics/pylith `4ea6c91cf` · 2023-05-05 · Brad Aagaard (PyLith lead, USGS) — "FIX: Set
  Jacobian lag in GreensFns to avoid reassembling Jacobian (permits use of initial guess optimization)."
  ```diff
           err = SNESSetType(_snes, SNESKSPONLY);PYLITH_CHECK_ERROR(err);
  +        err = SNESSetLagJacobian(_snes, -2);PYLITH_CHECK_ERROR(err);
  ```
  At the commit this is `libsrc/pylith/problems/GreensFns.cc:247`. On current main it is
  `libsrc/pylith/problems/GreensFns.cc:241-242`, verified in the shallow clone.
- **Fact**: a Green's-function run solves the same linear elastic problem once per fault-slip impulse
  (the loop is at `GreensFns.cc:318-326`, one `SNESSolve` per impulse). Only the right-hand side changes, so
  the Jacobian is constant over all N impulses. With lag -2 the Jacobian is built once and never again, and
  because the matrix state never changes PETSc keeps the preconditioner too. Must be declared: it is physics
  (linear elasticity) plus the structure of the problem.
- **Tessera rule**:
  `if constant_jacobian(snes), petsc.snes_set_type(snes, SNESKSPONLY) -> petsc.snes_set_type(snes, SNESKSPONLY); petsc.snes_set_lag_jacobian(snes, -2)`.
  An alternative anchors on `SNESSetJacobian(snes, A, P, f, ctx)`.
- **Expected win**: N-1 Jacobian assemblies and N-1 preconditioner setups (for example ML/GAMG) saved, for N
  often in the hundreds. This could be large, but no number is quoted.
- **Benchmark**: `examples/strikeslip-2d/step05_greensfns.cfg`, `examples/subduction-3d/greensfns.cfg`,
  `tests/fullscale/linearelasticity/greensfns-2d/*`. **Build: hard.** PyLith 4 needs a PETSc branch
  (knepley/pylith), spatialdata, pythia, and SWIG/Python, so it is not buildable against Debian 3.19 without
  significant work. Confidence High (evidence), Low (reproducibility here).
- Related, older: `254014fc3` (2009): `KSPSetOperators(..., SAME_NONZERO_PATTERN)` became
  `SAME_PRECONDITIONER` when `!jacobian->valuesChanged()`. The same rule with a runtime guard, in the
  pre-3.5 API.

## G4 — PETSc snes ex56: MAT_SYMMETRIC then MAT_SPD declared on the elasticity Jacobian (built and measured: no gain)

- **Commits** (petsc/petsc, local clone):
  - `9097086b2ec` · 2020-03-02 · Richard Tran Mills (PETSc developer, ANL) — "Inform PETSc in SNES tutorial
    ex56 that the operator is symmetric."
    ```diff
    +    ierr = MatSetOption(Amat,MAT_SYMMETRIC,PETSC_TRUE);CHKERRQ(ierr);        /* Some matrix kernels can take advantage of symmetry if we set this. */
    +    ierr = MatSetOption(Amat,MAT_SYMMETRY_ETERNAL,PETSC_TRUE);CHKERRQ(ierr); /* Inform PETSc that Amat is always symmetric, so info set above isn't lost. */
    ```
    Follow-up `a8736bf834d` (2020-06-03): "Add seqaijmkl case to SNES ex56 to test PtAP for symmetric
    matrices". The motivating kernel was AIJMKL's symmetric PtAP, which is not in the Debian build.
  - `0e75e42f1ce` · 2020-06-16 · Mark Adams (GAMG author, LBNL) — "cleaning up ex56, eigest matsetblocksize":
    `+ MatSetOption(Amat,MAT_SPD,PETSC_TRUE);`, and in the same diff **deletes** `-pc_gamg_esteig_ksp_type cg`
    (and `-mg_levels_esteig_ksp_type cg`) from the test arguments. The fact replaced the hand-picked solver.
- **Code in 3.19.6** (verified: `/usr/share/petsc/3.19t64/share/petsc/examples/src/snes/tutorials/ex56.c:351-356`):
  `DMCreateMatrix(dm,&Amat); MatSetOption(Amat,MAT_SYMMETRIC,..); MatSetOption(Amat,MAT_SYMMETRY_ETERNAL,..);
  MatSetBlockSize(..); MatSetOption(Amat,MAT_SPD,..); MatSetOption(Amat,MAT_SPD_ETERNAL,..)`, then
  `SNESSetJacobian(snes,Amat,Amat,NULL,NULL)` at :375.
- **Tessera rule**:
  `if SPD(A), petsc.snes_set_jacobian(snes, A, P, f, ctx) -> petsc.snes_set_jacobian_spd(snes, A, P, f, ctx)`.
  The wrapper sets MAT_SYMMETRIC, SYMMETRY_ETERNAL, MAT_SPD and SPD_ETERNAL, then calls SNESSetJacobian.
  Fact: Q2 linear elasticity with Dirichlet dofs removed by DMPlex gives an SPD Jacobian (a symmetric,
  coercive bilinear form). It must be declared, as a statement-level `tessera_guarantees("SPD(Amat)")`
  after DMCreateMatrix, because the Jacobian comes from DMPlex FEM callbacks and not from a user function.
- **What the flags buy in 3.19** (read in `v3.19.6` source):
  - MAT_SYMMETRIC: `MatCreateGraph_Simple_AIJ` skips `MatTranspose` + `MatAXPY` when symmetrizing the GAMG
    graph (`src/mat/impls/aij/mpi/mpiaij.c`, the `symmetrize` branch of MatCreateGraph_Simple_AIJ). The flag
    is also propagated to the coarse levels (`gamg.c:401-410`).
  - MAT_SPD: the GAMG prolongator-smoothing eigenvalue estimate uses CG instead of GMRES (`agg.c:727`). The
    Chebyshev eigenvalue-estimate KSP does the same (`cheby.c:792`).
  - At one rank the default PC becomes ICC instead of ILU (`precon.c:27`), which is irrelevant here since
    the example uses GAMG.
- **Measured** (`scratchpad/g_ex56/`, `ex56_with` = Debian file and `ex56_without` = lines 352-353 and
  355-356 deleted; 16×16×16 Q2, N = 89,373, CG + GAMG + Chebyshev/Jacobi, one core, one run each):
  SNESSolve 8.619 s vs 8.592 s, KSPSolve 1.330 vs 1.322, 17 iterations in both. MatTranspose/MatAXPY:
  2 calls/0.009 s with the flags vs 4 calls/0.043 s without. Eigenvalue estimate on the fine level:
  emax 2.0565 (CG) vs 2.0653 (GMRES).
  **Net: no measurable speedup (±0.3%) at one rank on this build.** It is still a clean,
  byte-identical-source demo that Tessera re-derives the declaration, and possibly a parallel (-np 4, where
  MPIAIJ graph symmetrization costs communication) or AIJMKL-build win. Neither has been measured.
- The tutorial half of `d24ecf33848` (prior G3: Mark Adams, 2020-06-25) did the same in **ksp ex54/55/56**:
  `+MatSetOption(Amat,MAT_SPD,PETSC_TRUE)` and removal of `-mg_levels_esteig_ksp_type cg` from 8 test lines.
  Those files are already used in the Tessera benchmarks.
- Category G; confidence High (evidence), Low (speedup).

## G5 — MOOSE linear SIMPLE: reuse the pressure-Poisson preconditioner across SIMPLE iterations (AI-assisted)

- **Commits**: idaholab/moose `0bdea4610d` · 2026-06-06 · Guillaume Giudicelli (MOOSE Navier-Stokes
  developer, INL) — "Add pressure preconditioner reuse frequency to the linear SIMPLE solver". It builds on
  `07bba9c9bf` (same day), which changed the input file: momentum PC hypre to SOR, pressure
  `-ksp_reuse_preconditioner`. **"Together these cut the solve time ~28% on a refined version of this case."**
  Both carry `Co-Authored-By: Claude Opus 4.8`.
- **Diff** (`modules/navier_stokes/src/executioners/LinearAssemblySegregatedSolve.C:445-449` at the commit):
  ```cpp
  pressure_solver.reuse_preconditioner(
      (_pressure_pc_solve_counter % _pressure_pc_recompute_frequency) != 0);
  ++_pressure_pc_solve_counter;
  auto its_res_pair = pressure_solver.solve(mmat, mmat, solution, rhs);
  ```
  (libMesh `PetscLinearSolver::reuse_preconditioner` calls `KSPSetReusePreconditioner`.)
- **Fact**: "the pressure (Poisson-like) operator changes slowly between SIMPLE iterations". This is an
  **approximate**, heuristic fact: correctness is kept (the preconditioner is only a preconditioner), and
  iteration counts are reported unchanged.
- **Tessera rule**: `if pc_reusable(A), libmesh.petsc_solve(s, A, A, x, b) -> libmesh.reuse_preconditioner(s, true); libmesh.petsc_solve(s, A, A, x, b)`.
  The every-N counter logic is user code and outside Tessera's reach. Only "always reuse within a step" is
  expressible.
- **Benchmark**: `modules/navier_stokes/test/tests/finite_volume/ins/lid-driven/linear-segregated/lid-driven-segregated.i`.
  Build is hard: MOOSE pins its own PETSc (3.2x) and libMesh, and 3.19 is not supported. Confidence Medium
  (quoted number, but AI-assisted, heuristic, and part of the 28% is the input-file change).
- Related, not AI-assisted: the same pattern in an OpenFOAM/petsc4Foam user repo
  (catalinzisu/ProiectSiemens `9d6bbc0022`, 2026-08-23): PC rebuild every 2 iterations gave 124.8 s -> 100.6 s
  (**19.4%**); frequency 5 **diverged**. This is configuration only (an OpenFOAM dictionary), so it is out of
  reach, but it is good evidence that the "reuse" fact is approximate and needs a bound.

## G6 — petsc4Foam: AIJ -> SBAIJ when the OpenFOAM matrix is symmetric

- **Commit**: develop.openfoam.com/modules/external-solver `7bba69f` · 2019-03-15 · Simone Bnà (CINECA,
  petsc4Foam author) — "Use SBAIJ format for symmetric matrices". In `src/petsc/csrMatrix/solvers/petscSolver.C`:
  ```cpp
  // for symmetric matrices we use the type MATMPISBAIJ
  if ( matrix_.symmetric()) { MatSetType(A, MATMPISBAIJ); MatMPISBAIJSetPreallocation(...);
                              MatSetOption(A, MAT_SYMMETRIC, PETSC_TRUE); }
  ```
  Follow-up `cb001f8` (2020-03-05): "optimized ldu2csr conversion for symmetric matrices" (insert only the
  upper triangle into SBAIJ; set MAT_SYMMETRIC, SYMMETRY_ETERNAL and STRUCTURALLY_SYMMETRIC).
- **Tessera rule**: `if symmetric(A), petsc.mat_set_type(A, MATMPIAIJ) -> petsc.mat_set_type(A, MATMPISBAIJ)`,
  plus a preallocation swap in the wrapper. SBAIJ ignores lower-triangle insertions by default; PETSc
  `71dad5bbabe` (2011) made that the default. The same idea appears in PyLith `afa3e96e4` (2009, Python
  default "aij" -> "sbaij") and in manapy `71c07ceca5` (2026, Python: "matrice PETSc sbaij ... ~1.5x SpMV").
  Both of those are out of reach (Python).
- **Fact**: OpenFOAM's `lduMatrix::symmetric()` (for example the pressure equation). The application knows
  it at runtime, so it would be a declared fact per solver dictionary.
- **Benchmark**: petsc4Foam tutorials (pitzDaily/lid-driven with `solver petsc`). Hard: needs an OpenFOAM
  build. The same rule can be demonstrated on bench_kspsolve instead. Confidence Medium.

## G7 — SLEPc SVD: skip orthogonalization of left vectors when A is SPD (library-internal, nested pattern)

- **Commit**: slepc `65909471c` · 2022-01-30 · Stefano Zampini (PETSc/SLEPc developer, KAUST) — "SVDComputeVectors_Left:
  Skip U construction if matrix is known to be spd". In `src/svd/interface/svdsolve.c`:
  ```diff
  -    PetscCall(BVMatMult(svd->V,svd->A,svd->U));
  -    PetscCall(BVOrthogonalize(svd->U,NULL));
  +    PetscCall(MatGetOption(svd->A,MAT_SPD,&pd));
  +    if (pd) { PetscCall(BVCopy(svd->V,svd->U)); }
  +    else { BVMatMult(V,A,U); for (i..) BVScaleColumn(U,i,1/sigma_i); }   /* also drops the QR */
  ```
- **Tessera rule** (nested):
  `if SPD(A), slepc.bv_orthogonalize(slepc.bv_mat_mult(V, A, U:val=out), R) -> slepc.bv_copy(V, U)`.
  Why it holds: for an SPD matrix the SVD is the eigendecomposition, so U = V. The `else` branch is a second,
  fact-free identity: A vᵢ = σᵢ uᵢ, so scaling replaces the QR.
- **Reproducibility**: medium-low. The call site is inside libslepc, and the fact is set by the application
  on the Mat, so it has to cross from the app into the library. A demo would compile a copy of
  `svdsolve.c` into the app, or rebuild SLEPc 3.19.2 (Debian's `libslepc-real3.19-dev` is downloadable)
  with the plugin. Confidence High (math), Low (demo).

## G8 — PETSc Tao PDIPM: LU -> Cholesky once the KKT matrix is symmetric

- **Commit**: petsc `12d688e0898` · 2020-10-13 · Rylee Sundermann (student contributor) — "Change the KKT
  matrix used by pdipm solve to a symmetric indefinite matrix to use MUMPS Cholesky."
  `src/tao/constrained/impls/ipm/pdipm.c`: `-  PCSetType(pc,PCLU);  +  PCSetType(pc,PCCHOLESKY);`, together with
  186 lines that reformulate the KKT system into symmetric form (`-tao_pdipm_symmetric_kkt`).
- **Rule**: `if symmetric(K), petsc.pc_set_type(pc, PCLU) -> petsc.pc_set_type(pc, PCCHOLESKY)` (MUMPS
  `sym=2`, LDLᵀ). Only the PC swap is a Tessera rewrite. The KKT reformulation is algorithmic (out of reach).
- **Benchmark**: `src/tao/constrained/tutorials/ex1.c` (shipped by Debian). In 3.19 both paths exist behind
  `-tao_pdipm_symmetric_kkt`, but they solve different KKT systems, so a clean one-fact demo is not
  available. Confidence Medium (evidence), Low (demo).

## G9 — libCEED multigrid example: finite-difference coloring Jacobian -> exact COO assembly

- **Commit**: CEED/libCEED `53b04fa6` · 2021-09-09 · Jed Brown — "examples/petsc/multigrid: assemble
  matrix analytically instead of coloring".
  `- SNESComputeJacobianDefaultColor(snes_dummy, X[0], mat_O[0], mat_coarse, NULL);` becomes
  `+ CeedOperatorLinearAssembleSymbolic(...); MatSetPreallocationCOO(...); CeedOperatorLinearAssemble(op, coo_values); MatSetValuesCOO(...)`.
- **Fact**: the coarse residual `FormResidual_Ceed` is the action of a linear libCEED operator
  (`user_O[0]->op`), so its Jacobian is exactly assemblable. Coloring with finite differences is both
  slower and approximate.
- **Rule**: `if linear_ceed_operator(ctx), petsc.snes_compute_jacobian_default_color(snes, X, J, P, ctx) -> ceed_assemble_coo(ctx.op, P)`.
  The RHS wrapper is about 15 lines, and the dummy-SNES setup also disappears (not expressible). Medium-low.
- **Benchmark**: `examples/petsc/multigrid.c` (prints solve time and DoFs/s). libCEED builds with a plain
  `make`, and the example needs PETSc ≥ 3.16 COO, so 3.19 is OK. Medium build.

## G10 — openCARP EMI: reuse the stiffness sparsity for the mass matrix

- **Commit**: openCARP `a4505260` · 2026-05-29 · "fatemeh" (openCARP EMI developer) — "Reuse PETSc sparsity
  pattern for EMI volume mass matrix". Adds `MatDuplicate(M.data, MAT_DO_NOT_COPY_VALUES, &data);
  MatSetOption(data, MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE)` (`numerics/petsc/SF_petsc_matrix.h`) and, in
  `physics/emi.cc`: "mass_emi and stiffness_emi have the same volume FEM sparsity pattern."
- **Rule**: `if same_pattern(M, K), petsc.mat_create_preallocated(M:val=out, ...) -> petsc.mat_duplicate(K, MAT_DO_NOT_COPY_VALUES, M:val=out)`.
  The call sites sit behind openCARP's `SF::petsc_matrix` wrapper class, so this needs annotating the
  wrapper. Medium-low. Build: openCARP (CMake, PETSc) is medium-hard; 3.19 compatibility is unverified.

---

## Existence proofs: libraries already dispatch on the fact (not demos by themselves)

- **E1** PETSc `ba8a7149090` · 2004-03-18 · Barry Smith (PETSc lead): "set ICC instead of ILU if matrix is
  known to be symmetric". This is `PCGetDefaultType_Private` (`precon.c:27-30` in 3.19), which explains
  half of the bench_kspsolve win.
- **E2** SLEPc `93ae216ba` · 2019-07-23 · Jose E. Roman (SLEPc lead), "Requested-by: Pierre Jolivet":
  "ST: use Cholesky instead of LU when matrices are symmetric or Hermitian". `stsles.c`:
  `PCSetType(pc, asymm?PCCHOLESKY:PCLU)` via `MatIsSymmetricKnown` (or SBAIJ type).
- **E3** PETSc `6fdc2a6de2` (2010, MUMPS sym=1 under MAT_SPD) = prior G4. PETSc `d24ecf33848` (2020,
  Chebyshev estimates use CG under MAT_SPD) = prior G3.
- **E4** DOLFIN `7df6869e05` (2008, Garth Wells): "Use cg Krylov solver inside LinearPDE when matrix is
  symmetric". `02d76f24e9` (2013, Patrick Farrell): "If the LinearVariationalSolver knows it is symmetric,
  tell the LUSolver ... Cholesky". `14db8363e5` (2017): "Pick Cholesky solver in PETScLUSolver based on
  matrix symmetry flag". FreeFEM `b37b5c107` (2020): Hermitian (sym=1) vs symmetric (sym=2) MUMPS dispatch.

## Cautionary pairs: a declared fact was wrong or redundant, then reverted

- **C1** DOLFIN `9d42eb3b08` · 2009-06-04 · Garth Wells, "Use Cholesky solver for C-H eqn."
  (`NewtonSolver("lu")` -> `("cholesky")`), reverted **the same day** by `70457e4b01`, "Switch CH demo back
  to lu (**matrix not positive definite**)". The matrix was symmetric but not SPD. This argues for keeping
  `symmetric` and `SPD` as distinct facts and for rules that need only the weaker one (Cholesky -> LDLᵀ).
- **C2** DOLFIN `3eb3330e16` · 2014-03-06 · Nico Schlömer, "use CG for pressure update in C++"
  (`solve(A2,p,b2,"gmres",prec)` -> `"cg"`), changed to `"bicgstab"` by `491feb9e8a` (2015, Jan Blechta). The
  reason: `bc.apply(A2,b2)` zeroes rows but not columns, so the *assembled* matrix is not symmetric even
  though the PDE operator is. The same commit also applies the BC to the initial guess, which makes CG safe
  again; the Python note blames an Eigen backend bug. The fact must be about the matrix as assembled, and a
  runtime `MatIsSymmetric` guard would have caught it.
  Measured here out of interest (`scratchpad/g_ns/`): on the shipped L-shape mesh, bicgstab and cg give the
  same time (1.41 s wall, 900 solves), because the problem is too small to matter.
- **C3** BOUT++ `6c0d6b487` (2022-11-17, David Bold): with PETSc ≥ 3.18, replaced the removed
  `PCGAMGSetSymGraph` with `MatSetOption(op, MAT_SYMMETRIC, TRUE)`. Four days later `4fd461c94` ("Do not
  specify that the matrix is symmetric") removed it (`src/invert/laplace/impls/petsc3damg/petsc3damg.cxx`),
  because the 3D Laplacian with its BCs is not symmetric. Wrong fact.
- **C4** Ratel `16878f80` -> `b47acd9e` (see G2): an explicit CG choice was deleted as redundant once the
  fact was declared. This is the positive version of the lesson.

## Considered and excluded

- **Loop restructuring**: PISM `0ddbff5aa` (2020, "Speed up Jacobian assembly by using symmetry":
  `for s=0` -> `for s=t` plus a mirror loop). deal.II `873b93c872`/`b6a2ff9007` (prior round).
- **Approximation, not an identity**: PISM `e1bfb6ab4` (2026, Andy Aschwanden): `KSPSolveTranspose` ->
  `KSPSolve` because the Blatter Jacobian is "nearly symmetric". The message says itself that it is an
  approximate adjoint. The exact rule `if symmetric(J): KSPSolveTranspose -> KSPSolve` is valid, but this
  commit does not justify it.
- **Pure robustness or correctness**: libCEED `4ab73d81` (2020, PREONLY -> CG "to get correct
  convergence"). Chaste `9c825101e`/`52de63bba` (2012, ICC only in serial, else bjacobi; "ILU doesn't work
  with new matrix"). PETSc `eede4a3f727` (2024, MAT_SPD false after a sign switch). BOUT++ `81e7772f94`
  (force Jacobian recompute).
- **Options or configuration only** (no C/C++ call changes): PETSc `86081d6ed52` (SNES ex13 test args
  GMRES -> CG). libMesh `468f4dd5c3` (2012, Makefile `-ksp_type cg -pc_type icc`). MOOSE `07bba9c9bf` (.i
  file). PyLith `afa3e96e4`/`f6af48771`/`eb1738360` (Python/.cfg defaults). ProiectSiemens (OpenFOAM
  dictionary).
- **Library feature additions, not fact-driven rewrites**: libMesh `6d362994cf` (2015, KSPSetReusePreconditioner
  support), `d71f607e2e`, `c6f31e11c7`. DOLFIN `12b911c367` (2015). dolfinx `062dba5302` (2017, "Avoid
  reassembling matrices on subsequent SNES solves": internal bookkeeping). SLEPc `a8d85a537` (2003,
  SAME_NONZERO_PATTERN in ST).
- **Python-only call sites** (out of reach): firedrake `942c10c97` ("Exploit symmetry in
  SchurComplementBlockCholesky"), `63384df98` (MINRES); DOLFIN `4d3b1c2e72` (`project()` default lu -> cg);
  manapy `71c07ceca5`.
- **Tutorial restructurings**: PETSc `a40fafeab1e` (ex59, moved MAT_SPD settings), `bd58689b6fa` (ex7, test
  addition), `9899f194e30` (ex10, MatEqual -> MatIsSymmetric).

## Dead ends (searched, nothing usable)

- **deal.II** (68k commits, local): no fact-driven PETSc/SLEPc call swaps in `examples/` or the PETSc/MUMPS
  wrappers. MUMPS `posdef`/`symmetric` AdditionalData came in as a new feature (`3c520eb869`, 2025).
- **Chaste**: history before Dec 2011 is squashed into one import commit (`af0e41ac2`), so the commits that
  introduced `SetMatrixIsSymmetric(true)` + `SetKspType("cg")` (for example
  `pde/src/solver/SimpleLinearEllipticSolver.cpp:89-90`) cannot be reverted as commits. Current code is a
  category-1/3 existence proof only.
- **ExaGO**: MAT_SYMMETRIC and Hessian-symmetry commits are interface requirements for IPOPT/PIPS, not speed.
- **FreeFEM**: PETSc-plugin work (Jolivet) is interface or feature development. `9b0bc41bf` ("Huge performance
  issue with unsymmetric matrix assembly fixed") is an assembly bug.
- **libCEED**: only G9 qualifies. **pism**: only the excluded pair. **underworld3**: Python/Cython, no C-level
  rewrites. **BOUT++**: only the cautionary C3. **FEMuS**: `github.com/FEMuS/femus` resolved to an unrelated
  repository. **MoFEM** (`likask/mofem-cephas`): clone failed (repo moved, auth prompt), not pursued.
- **GitHub-wide `gh search commits`**: the search API allows 30 requests/min, and the first sweep hit
  HTTP 403, so most mining used local full clones (`git log --grep`, `-S`, `-G` restricted to C/C++ files).
  The wide queries for "MAT_SPD", "SNESSetLagJacobian", "KSPSetReusePreconditioner", "EPS_GHEP",
  "KSPMINRES symmetric", "SNESKSPONLY linear" and "MATSBAIJ symmetric faster" returned mostly PETSc forks
  and unrelated repos. The useful ones were manapy, ProiectSiemens and BOUT++, all covered above.
- **SLEPc tutorials**: no commit switches an existing example from NHEP to HEP/GHEP. Examples are born
  with the right problem type (for example `d841f2459`, 2021, a new example "recovering symmetry in
  self-adjoint matrix").

## Reproduction notes

- `scratchpad/g_stokes/`: G1 binaries (`main`, `main_tfqmr`), `run.txt`. To run:
  `LD_LIBRARY_PATH=scratchpad/debs/root/usr/lib/x86_64-linux-gnu PETSC_OPTIONS="-log_view -ksp_converged_reason" taskset -c 6 ./main`.
- `scratchpad/g_ex56/`: G4 (`ex56_with`, `ex56_without`, `run16.txt`); options in the file header of run16.
- `scratchpad/g_ns/`: C2 measurement.
- `scratchpad/debs/root/`: extracted legacy DOLFIN 2019.2, SLEPc 3.19.2 and PARPACK (Ubuntu noble, built
  against PETSc 3.19). Nothing was installed system-wide.
- For a Tessera arm of G1: build `main.cpp` with reactant-clang and `-include tessera_dolfin.h`, which
  declares the rule and `symmetric(A)`/`SPD(P)` at the `assemble_system` statements. Use main_tfqmr.cpp
  (hard-coded `"tfqmr"`, as in the pre-commit source) as the input. The C++ constructor and string operand
  matching still has to be confirmed in the plugin.
