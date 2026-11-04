# Real C/C++ PETSc applications, group A: Tessera rewrite reconnaissance

Scope: MOOSE, libMesh, PyLith, PISM, Chaste, PetIGA, plus other C/C++ PETSc apps found by
`gh search code KSPSetOperators` (TopOpt_in_PETSc, feenox, LaMEM, ...).
Clones (depth 1, except PetIGA full history) are under `scratchpad/clones/`. All checks were run
against Debian PETSc 3.19.6 (`/usr/lib/petscdir/petsc-real`). Nothing under /mnt2 was modified.

Commits checked: libMesh 7017840 (2026-09-28), MOOSE 4bc5ac47 (2026-09-28), PetIGA cc362e1
(HEAD) / 8fd3cdc (library built for 3.19), PISM 6314953, PyLith 4f90c03, Chaste 44724eb,
feenox 0696502.

## What was built and run locally

| app | build against /usr PETSc 3.19 | time taken | notes |
|---|---|---|---|
| **PetIGA** | yes: library at 8fd3cdc (2023-09, the last commit before the 3.20 API change) with `make all`; demos from HEAD built with `mpicc -DPetscAssertPointer=PetscValidPointer` | about 1 min | C only, plus a little Fortran. The PETSc `rules` file breaks the demo makefile (`clean` has both `:` and `::` entries), so the demos were compiled by hand. |
| **libMesh** | yes: `configure --with-methods=opt --disable-slepc --disable-fortran --disable-metis --disable-parmetis` (the bundled METIS clashes with Debian's `libmetis.so.5`: TLS symbol `gk_cur_jbufs`), `make -j96` | about 15 min | Examples built by hand with `libmesh-config`. |
| feenox | yes: `./autogen.sh && ./configure --without-slepc && make` | about 2 min | Meshes came from `pip install gmsh` in a scratch venv. |
| MOOSE, PyLith, PISM, Chaste | not tried | | Heavy: MOOSE pins its own PETSc, PyLith needs spatialdata/pythia and PETSc main, Chaste needs Boost/VTK/Xerces/XSD, PISM needs udunits. |

Benchmark method: 1 MPI rank, pinned with `taskset`, 3 interleaved rounds, medians. The machine
was shared (load 8 to 30 on 192 cores) and part of the PetIGA run overlapped a `make -j96`, so the
numbers are only indicative. The rewrite was **emulated with command-line options**: KSPSetOperatorsSPD
sets MAT_SPD and CG, and PETSc then picks ICC by default, which is the same as `-ksp_type cg -pc_type icc`.
Raw results: `scratchpad/bench/petiga_results.txt`, `scratchpad/bench/libmesh_results.txt`.
Scripts: `scratchpad/bench/petiga_bench.sh`, `scratchpad/bench/libmesh_bench.sh`.

---

## Ranked findings

### 1. libMesh `systems_of_equations_ex4` and `ex6`: humans added CG by hand, and taking it out makes the default solver fail. **G + 2, High, benchmarked**

**G1: libMesh commit 48ce7665c4 (2012-03-29, Makefile), now `examples/systems_of_equations/systems_of_equations_ex4/run.sh:9`**
> "set default Krylov solver to CG for linear elasticity example (via the Makefile commandline), since CG is much faster than GMRES for this symmetric PDE"
```
-	@$(LIBMESH_RUN) $(target) $(LIBMESH_OPTIONS)
+	@$(LIBMESH_RUN) $(target) -ksp_type cg $(LIBMESH_OPTIONS)
```
Today `run.sh:9` has `options="-ksp_type cg"`. The benchmark line `# benchmark_example 1 ... "-nx 500 -ny 100"` is commented out at line 14.

**G2: libMesh commit c0d75c6f1e (2015-09-23), "Demonstrate SolverConfiguration in systems_of_equations_ex6.C"**,
now at `examples/systems_of_equations/systems_of_equations_ex6/systems_of_equations_ex6.C:92-110,527-528`:
```cpp
  // This class allows us to set the solver and preconditioner
  // to be appropriate for linear elasticity.
  virtual void configure_solver()
  {
    LibmeshPetscCall2(..., KSPSetType(_petsc_linear_solver.ksp(), const_cast<KSPType>(KSPCG)));
    LibmeshPetscCall2(..., PCSetType(_petsc_linear_solver.pc(), const_cast<PCType>(PCBJACOBI)));
  }
...
  petsc_linear_solver->set_solver_configuration(petsc_solver_config);   // line 528
```
The libMesh default it overrides is `src/solvers/linear_solver.C:46-47`: `_solver_type (GMRES), _preconditioner_type (ILU_PRECOND)`.
libMesh never sets MAT_SPD or MAT_SYMMETRIC anywhere (grep of src/ and include/).

**Measured.** 1 core, medians of the rounds in `libmesh_results.txt`. "Reverted" means ex4 run without
`-ksp_type cg`, and ex6 with line 528 commented out (`soe_ex6_reverted.C`):

| case | libMesh default GMRES(30)+ILU | human fix (CG+ILU, or CG+bjacobi/ILU) | Tessera-style CG+ICC |
|---|---|---|---|
| soe_ex4, `-nx 250 -ny 50` (2D elasticity), 3 rounds | **DIVERGED_ITS at 5000 its**, 17.17 s | 2030 its, 5.92 s (2.9x) | 2014 its, 6.06 s (2.8x) |
| soe_ex4, `-nx 500 -ny 100` (the commented benchmark size; 1 run) | **DIVERGED_ITS at 5000**, 73.5 s | 3440 its, 41.2 s | 4073 its, 50.7 s |
| soe_ex6, `-nx 80 -ny 20 -nz 10` (3D elasticity), 3 rounds | **DIVERGED_BREAKDOWN at 2790 its**, 17.23 s | 261 its, 2.45 s (7.0x) | 261 its, 2.38 s (7.2x) |

So with libMesh's defaults both examples **fail to converge**, silently: libMesh prints the reason
and carries on with the unconverged vector. Stating SPD gives convergence and a 2.9x to 7.2x
end-to-end speedup. This is the strongest "revert and re-derive" demo found.

**Rule.** The operator is libMesh's system matrix, not a PETSc handle in user code, and the
`KSPSetOperators` call is at `src/solvers/petsc_linear_solver.C:541-543`, inside libMesh, far from the
fact. The rewrite therefore belongs at the libMesh API level:
```
if SPD(sys), libmesh.lis_solve(sys) -> libmesh.lis_solve_spd(sys)
```
Here `lis_solve_spd(sys)` = `sys.get_linear_solver()->set_solver_type(CG)` followed by `sys.solve()`. It
is exactly what ex6's `PetscSolverConfiguration` does by hand, and it can also set MAT_SPD through
`KSPGetOperators`. The fact comes from the assembly callback (`assemble_elasticity`: the linear-elasticity
bilinear form with Dirichlet data is SPD) attached through `system.attach_assemble_function(...)`.
**Open Tessera question:** this needs C++ member-function ops and a way to carry a fact from a
function-pointer argument (or from a per-program guarantee on `attach_assemble_function`) to the system
object. PETSc-level annotation alone cannot do it, because the handle walk cannot cross libMesh's virtual `solve()`.
Must be declared: SPD cannot be runtime-guarded.

**Pitfall, verified:** the fact is **not** "the PDE is SPD". With AMR hanging nodes, libMesh's
default `asymmetric_constraint_rows=true` makes the assembled matrix nonsymmetric. On
`subdomains_ex1 -d 3 -n 60` (Poisson with a refined band of hanging nodes), `-ksp_type cg -pc_type icc`
**diverged** (DIVERGED_DTOL after 1374 its), while GMRES+ILU converged in 50 its. Dirichlet
constraints alone keep the matrix symmetric (introduction_ex4, below). The declared fact has to cover
the discretization, not just the physics.

Build: libMesh about 15 min, examples one `libmesh-config` compile each. Only one `-include` header is
needed per example, but it needs the C++ method support noted above.

### 2. PetIGA SPD demos: the pattern is identical to bench_kspsolve.c. **Categories 1/2/3, High, benchmarked, easiest build**

PetIGA (dalcinl/PetIGA, a pure-C isogeometric FEM framework on PETSc). The demos call
`IGAComputeSystem(iga,A,b)` and then `KSPSetOperators(ksp,A,A)` in `main`, with only non-mutating calls in
between. That is the same structure as `FillCOO` then `KSPSetOperators` in the existing benchmark. The
default solver is GMRES(30)+ILU(0).

Sites (HEAD, line numbers verified):
- `demo/Poisson3D.c:51,55` (also `Poisson1D.c:48,52`, `Poisson2D.c:49,53`), no SPD flag:
  ```c
  ierr = IGAComputeSystem(iga,A,b);CHKERRQ(ierr);        // 51
  ierr = IGACreateKSP(iga,&ksp);CHKERRQ(ierr);
  ierr = KSPSetOperators(ksp,A,A);CHKERRQ(ierr);         // 55
  ierr = KSPSetFromOptions(ksp);CHKERRQ(ierr);
  ```
- `demo/Elasticity3D.c:79,84`: 3D linear elasticity, no flag.
- `demo/Poisson.c:83-84,89,93` and `demo/Laplace.c:124-125,130,136`: `MatSetOption(A,MAT_SPD,PETSC_TRUE)`
  is set **before** `IGAComputeSystem`, and **PETSc 3.18+ silently drops it**. `MatAssemblyEnd`
  resets `spd` unless `spd_eternal` is set (`petsc/src/mat/interface/matrix.c:6021-6027`, introduced in
  b94d7ded0a0, 2022-07). `-ksp_view` confirms: GMRES + **ILU**, not ICC. The author stated the fact and it
  was lost.
- `demo/Elasticity.c:110-111,116` and `demo/NitscheMethod.c:166-169,173`: MAT_SPD is set **after**
  assembly, so PETSc picks ICC, but the Krylov method stays GMRES (the "flag by hand" arm of the README).
  The NitscheMethod test line in `demo/makefile` passes `-ksp_type cg` by hand.
- For comparison, humans did apply CG in `demo/Neumann.c:130-132`, `demo/Bratu.c:82-85,104-107`,
  `demo/Richards.c:52`, and `test/IGAProbe.c` / `test/IGACreate.c`.
  **G3: PetIGA efde256 (2013-11-20), "Fixes and enhancements to Bratu demo"** adds
  `MatSetOption(mat,MAT_SPD,...)` and `KSPSetType(ksp,KSPCG)` to both the SNES and TS paths.
  Timing is not useful: Bratu 3D 64³ is dominated by residual assembly, 7.15 s vs 7.34 s reverted.

Rule (the existing one, unchanged): `if SPD(A), petsc.ksp_set_operators(ksp, A, P) -> petsc.ksp_set_operators_spd(ksp, A, P)`.
Fact: in a per-program `-include` header,
`PetscErrorCode IGAComputeSystem(IGA iga, Mat A, Vec B) __attribute__((tessera_guarantees("SPD(A)")));`.
This is valid for Poisson1D/2D/3D and Elasticity3D, where the form is a symmetric coercive Galerkin form
with Dirichlet BCs. For Poisson.c and Laplace.c the same call also runs in the `-iga_collocation` branch,
which is **non**symmetric. There the fact must follow the Galerkin branch: either a statement-level guarantee
in the branch, or a library-expert rule "`MatSetOption(A, MAT_SPD, PETSC_TRUE)` establishes SPD(A)" plus
"IGAComputeSystem preserves SPD(A)", which is only valid per program. A neater library-level
formulation, if Tessera can attach facts to function-pointer arguments:
`IGASetFormSystem(iga, f, ctx)` with SPD_form(f) establishes SPD_form(iga), and `IGAComputeSystem(iga, A, b)`
propagates it to SPD(A).

Measured (1 core, medians of 3 interleaved rounds; "solve" = KSPSolve + PCSetUp from -log_view):

| demo / size | default GMRES+ILU total | CG+ICC total | end-to-end | solve-only | iterations |
|---|---|---|---|---|---|
| Poisson3D `-iga_elements 96 -iga_degree 1` (0.9M dof) | 3.21 s | 2.75 s | **1.16x** | 1.39x | 37 -> 38 |
| Poisson3D `-iga_elements 128 -iga_degree 1` (2.1M dof) | 9.76 s | 7.27 s | **1.34x** | 1.81x | 60 -> 45 |
| Poisson `-iga_dim 3 -iga_elements 96` (flag lost) | 3.45 s | 2.97 s | **1.16x** | 1.41x | 37 -> 38 |
| Laplace `-iga_dim 3 -iga_elements 96` (flag lost) | 5.89 s | 4.03 s | **1.46x** | 2.00x | 100 -> 67 |
| Elasticity `-iga_dim 3 -iga_elements 32` (flag set, GMRES+ICC -> CG+ICC) | 1.33 s (median; 1.03-2.06) | 1.21 s (0.89-1.79) | ~1.1x | ~1.25x | 102 -> 94 |
| Elasticity3D `-iga_elements 48` (BAIJ bs=3) | 2.43 s (median) | CG+ICC slower (2.77-3.32 s); CG+ILU 3.06 s median (2.29-3.78) | **no gain / slower** | | 81 -> 85 |
| Poisson3D `-iga_elements 64 -iga_degree 2` | 9.73 s | 9.47 s | 1.03x | 1.33x | 19 -> 19 |

Notes. At degree ≥ 2 the IGA quadrature assembly (IGAFormSystem) takes 80% of the run, so the gain
disappears end-to-end. Use degree 1 and large meshes. For vector problems in BAIJ format (Elasticity3D),
ICC(0) through SBAIJ is *slower* than ILU(0), and CG does not beat GMRES here (few restarts). That is a
real negative result and argues for a "CG only, keep the PC" wrapper for BAIJ matrices. Same accuracy
caveat as the README: each arm stops on its own preconditioned residual at rtol 1e-5.
L2Projection is not a useful benchmark (1 iteration; `IGAComputeErrorNorm` with 10-point rules
takes 50 s).

### 3. libMesh `introduction_ex4` (3D Poisson, HEX27, Dirichlet by constraints): nothing declares SPD. **Categories 1/2, High, benchmarked**

`examples/introduction/introduction_ex4/introduction_ex4.C:235,269-274,285`: `system.attach_assemble_function(assemble_poisson)`,
a `DirichletBoundary`, then `system.solve()` with libMesh's default GMRES+ILU. The Dirichlet constraints are
applied with `heterogenously_constrain_element_matrix_and_vector` (line 546), which keeps the matrix symmetric
on a conforming mesh. CG converged, see below.

`-d 3 -n 40` (about 531K dof), medians of 3 interleaved rounds: total 10.86 s -> 9.06 s with CG+ICC
(**1.20x**) and 8.86 s with CG+ILU (1.23x). KSPSolve+PCSetUp 6.83 -> 4.63 s (**1.47x**). 151 -> 115 its.
Rounds were noisy (round 2's default took 13.9 s). Same rule and fact route as finding 1. run.sh only runs
tiny sizes (`-d 3 -n 6`); pass `-n 40` for timing.

### 4. libMesh `PetscMatrix::add` always uses `MatAXPY(..., DIFFERENT_NONZERO_PATTERN)`. **Category 3 (unused fast path)/1, Medium, not timed**

`src/numerics/petsc_matrix.C:1038`:
```cpp
  LibmeshPetscCall(MatAXPY(this->_mat, a, X->_mat, DIFFERENT_NONZERO_PATTERN));
```
In PETSc 3.19, `MatAXPY_SeqAIJ` with DIFFERENT **does not check** whether the patterns match. It always
builds a new matrix (MatAXPYGetPreallocation, then row-by-row MatSetValues, then MatHeaderMerge;
`petsc/src/mat/impls/aij/seq/aij.c:2969-3009`), while SAME is one BLAS axpy. Hot callers are
`src/reduced_basis/rb_construction.C:989` (`truth_assembly`: `matrix->add(theta_q(mu), *get_Aq(q))` for
every q, at every truth solve in the greedy loop), `rb_construction.C:1068` (`add_scaled_Aq`),
`transient_rb_construction.C:372,433`, and `examples/miscellaneous/miscellaneous_ex2/miscellaneous_ex2.C:557`.
All Aq are `attach_matrix`ed to the same DofMap (`rb_construction.C:563-569`).

Rule: `if same_pattern(Y, X), petsc.mat_axpy(Y, a, X, DIFFERENT_NONZERO_PATTERN) -> MatAXPY(Y, a, X, SAME_NONZERO_PATTERN)`.
Two caveats. (a) After `matrix->zero()` and close the pattern is kept, but at the very first call
the system matrix may still be empty, so the fact holds from the second call on. (b) The fact-free fallback
`DIFFERENT -> UNKNOWN_NONZERO_PATTERN` is always safe: PETSc compares i/j arrays and downgrades itself.
The fact is a discretization invariant: every affine term is assembled on one mesh and one DofMap. If a term
is subdomain-restricted it is SUBSET, not SAME. It can be runtime-guarded (PETSc's UNKNOWN check *is* the guard).
Value: RB examples (`reduced_basis_ex3` has a `benchmark_example ... n_elem=150`) spend most of their time in
truth solves, so expect single-digit % end-to-end. **Not measured.**

Related, **MOOSE subchannel** (`modules/subchannel/src/problems/SubChannel1PhaseProblem.C:1214-1228`, same in
`TriSubChannel1PhaseProblem.C:1057-1077`, `QuadSubChannel1PhaseProblem.C:522-541`): four MatAXPYs per
assembly into `_amc_sys_mdot_mat` with `UNKNOWN_NONZERO_PATTERN`. The system matrix is the union of four
differently patterned terms, so PETSc's SAME check fails and the **full reallocation path runs on every
call**, on every outer iteration. `SUBSET_NONZERO_PATTERN` would be correct from the second assembly on,
because the union pattern is kept by `MatZeroEntries`. Matrices come from `createPetscMatrix`
(`include/problems/SubChannel1PhaseProblem.h:324-332`: MatCreate + MatSetUp, with no preallocation).
History: MOOSE 815f8fc68b / 979532c506 (2022-07-29) switched to "generic MatAXPY" and reverted it,
which shows the authors were poking at exactly this call. Needs a MOOSE build: **low benchmarkability**.

feenox `src/pdes/petsc_snes.c:175-193` / `petsc_ts.c:229-238`: `MatCopy(K, J, DIFFERENT_NONZERO_PATTERN)`
and three `MatAXPY(..., DIFFERENT_NONZERO_PATTERN)` per Jacobian, with the author's own comment
`// TODO: we want SAME_NONZERO_PATTERN!`. The fact holds (K, JK, Jb and M are all allocated from the same
mesh connectivity). Built and profiled: on a 3D nonlinear pellet (`tests/pellet-nonlinear.fee`, remeshed 6x finer)
MatCopy + MatAXPY take 0.21 s of 8.7 s (2.4%). Residual evaluation is 90%. **Rejected as a benchmark: too small.**

### 5. PISM SSAFEM / inverse: symmetric Jacobian, stated as MAT_SYMMETRIC only, solved by GMRES. **Category 2, Medium, not buildable cheaply**

- `src/stressbalance/ssa/SSAFEM.cc:1164`: `MatSetOption(Jac, MAT_SYMMETRIC, PETSC_TRUE)` at the end of
  every Jacobian assembly. SNES/KSP use PETSc defaults (GMRES + ILU/bJacobi) via `SNESSetFromOptions` (line 114).
- `src/inverse/IP_SSATaucForwardProblem.cc:79,561` and `IP_SSAHardavForwardProblem.cc:77,591`:
  `PCSetType(pc, PCBJACOBI)`, `KSPSetTolerances(rtol=1e-12)`, `KSPSetOperators(m_ksp, m_J_state, m_J_state)`,
  GMRES. The authors already use symmetry: the transpose solve at line 627 is a plain `KSPSolve` with J.
- Fact: the SSA is the Euler-Lagrange equation of a convex functional (Schoof 2006), so its Newton
  Jacobian is SPD wherever basal drag or Dirichlet data pins the rigid modes. That is physics, category 2.
  Rules: `if SPD(J), petsc.ksp_set_operators(...) -> ..._spd` in the inverse code (fact on
  `assemble_jacobian_state(u, J)`, which is in the same function as the KSPSetOperators). For SSAFEM, where
  SNES calls KSPSetOperators internally, the rewrite would be
  `if SPD(J): petsc.mat_set_option(J, MAT_SYMMETRIC, PETSC_TRUE) -> MatSetOption(J, MAT_SPD, PETSC_TRUE)`,
  which only switches the default PC to ICC. Picking CG needs a rule on `SNESSetFromOptions(snes)`.
- `src/stressbalance/blatter/jacobian.cc:214` also sets MAT_SYMMETRIC only (Blatter-Pattyn Jacobian, also from a convex functional).
- Benchmarkability: PISM needs NetCDF, GSL, FFTW, PROJ and UDUNITS2 (udunits is not installed) and a model setup.
  About an hour. Not attempted.

### 6. Chaste `SimpleLinearParabolicSolver`: SPD, constant matrix, but GMRES+Jacobi. **Category 1, Medium, not buildable cheaply**

`pde/src/solver/SimpleLinearParabolicSolver.cpp:39-52,75`: the matrix is `D∇φ·∇φ + (c/dt) φφᵀ`, SPD for an SPD
diffusion tensor and c > 0, and `mMatrixIsConstant = true`. It inherits LinearSystem's default
`mKspType = "gmres"; mPcType = "jacobi";` (`linalg/src/LinearSystem.cpp:99-100`), and there is even a
`/// \todo` there saying the default is inconsistent with ChasteDefaults.xml. Its sibling
`SimpleLinearEllipticSolver.cpp:89-90` sets `SetMatrixIsSymmetric(true); SetKspType("cg")`, and so do
`LinearParabolicPdeSystemWithCoupledOdeSystemSolver.hpp:358-359` and all the heart solvers. The parabolic
solver (and `CellBasedParabolicPdeSolver`, used by `ParabolicGrowingDomainPdeModifier` in cell-based
simulations) is the one left out. Caveat: Chaste applies Dirichlet BCs symmetrically only when
`SetMatrixIsSymmetric(true)` is set, so the rewrite has to set both, as the elliptic solver does. The
rewrite sits inside Chaste's `InitialiseForSolve`, not at a user call site, and needs Chaste-level
annotations. Chaste build (CMake, Boost, VTK, Xerces/XSD, parallel HDF5, PETSc) was not attempted.

### 7. TopOpt_in_PETSc (259 stars): SPD elasticity solved with FGMRES + MG with GMRES(4)/SOR smoothers. **Category 2, Low-Medium (multi-call), easy build**

`LinearElasticity.cc:638,650,656,723,730-741`: outer `KSPFGMRES`; MG smoothers
`KSPSetType(dksp, KSPGMRES); // KSPCG, KSPGMRES, KSPCHEBYSHEV (VERY GOOD FOR SPD)`; coarse GMRES+SOR.
The authors' own comment names the SPD alternative. The right rewrite needs the whole configuration to change:
Chebyshev/SOR smoothers make the preconditioner linear and symmetric, and only then may FGMRES become CG.
Changing one call is not enough, and CG with GMRES smoothers is invalid. One Tessera-shaped route:
SPD(K) on `AssembleStiffnessMatrix`, then `KSPSetOperators(ksp,K,K)` establishes SPDop(ksp), which
`KSPGetPC`/`PCMGGetSmoother` propagate (Galerkin coarse operators of SPD are SPD), then a rule
`if SPDop(dksp): KSPSetType(dksp, KSPGMRES) -> KSPSetType(dksp, KSPCHEBYSHEV)`. The outer FGMRES->CG change
is ordered *before* KSPSetOperators in `SetUpSolver`, so it needs a fact on the ksp that is only
established later. Hard. Builds with only PETSc (`makefile_ref`). Not timed.

---

## Dead ends / checked and rejected

- **MOOSE (framework)**: solver choice is data-driven from `.i` input files (`petsc_options_iname/value`,
  `solve_type`), applied through generic `PetscSupport.C` code. `solve_type = LINEAR` already maps to
  `-snes_type ksponly` (`PetscSupport.C:310-311`). Facts such as linearity, SPD and constant coefficients
  live in the input deck, not in C++ call sites, so they are out of reach for a compile-time rewrite.
  Only module-level direct PETSc code (subchannel, finding 4) is a candidate. SLEPc support (`SlepcSupport.C`)
  only sets a shell PC ("moosepc"), so there is nothing to rewrite.
- **PyLith**: all solver configuration is PETSc option strings (`libsrc/pylith/materials/Elasticity.cc:307-317`:
  `-pc_type gamg`, `-mg_fine_pc_type vpbjacobi`; Poroelasticity uses fieldsplit). With faults the system is
  a saddle point (Lagrange multipliers), so SPD is false. `GreensFns.cc:242` already uses
  `SNESSetLagJacobian(_snes, -2)` (reuse is done by hand). No C-level call sites. Heavy build.
- **libMesh `subdomains_ex1` / adaptivity examples**: the matrix is nonsymmetric because of hanging-node constraint
  rows (verified: CG diverges). Do not declare SPD here.
- **libMesh preconditioner reuse**: `KSPSetReusePreconditioner` is already exposed (`petsc_linear_solver.C:526,538`,
  `same_preconditioner`), and `SNESSetLagPreconditioner(-2)` via `reuse_preconditioner` (`petsc_nonlinear_solver.C:134,940-953`,
  history: c6f31e11c7 "Preconditioner reuse in petsc_nonlinear_solver", 2022). A Tessera rule
  "`if constant(A): set same_preconditioner`" would be valid for transient constant-coefficient examples,
  but libMesh examples mostly rebuild the matrix each step anyway. Not pursued.
- **PISM `Poisson.cc:75-91`**: reusing the matrix calls `KSPSetOperators` again with an unchanged `m_A`. PETSc
  already skips PC setup when the matrix state is unchanged. No gain.
- **Chaste `LinearSystem.cpp:720-752`**: already uses `KSPSetReusePreconditioner` when `mMatrixIsConstant`.
- **LaMEM `src/multigrid.cpp:356-360`**: `MatMatMatMult(R, A, P, MAT_REUSE_MATRIX)` looked like a
  `MatPtAP` candidate, but R is not a scaled Pᵀ: R uses a 12-point full-weighting stencil with 1/16 and 1/8
  weights (lines 533-554), and P is a different 8-point interpolation (lines 778+). The symbolic phase is
  already reused. Rejected.
- **feenox**: already sets MAT_SPD and picks CG/GAMG/Cholesky from its own symmetry flags
  (`src/pdes/petsc_ksp.c:190-218,252`, `mechanical/init.c:621`, `thermal/init.c:343`). A good example of an app
  that does it right. Only the SAME_NONZERO TODO is left (finding 4, too small).
- **PetIGA L2Projection / Bratu**: SPD and CG-applicable, but the solve is under 3% of runtime. Not benchmarks.
- **PetIGA Elasticity3D (BAIJ, bs=3)**: CG+ICC is 10-15% *slower* than GMRES+ILU, and CG+ILU is about even.
  Keep it as a negative control.
- **PETSc 3.18+ flag reset** (`matrix.c:6021-6027`): an app that sets MAT_SPD once before a re-assembly
  loop (PetIGA Poisson.c/Laplace.c, and Bratu's SNES Jacobian on Newton iterations 2+) silently loses it. A
  possible category-2 rule, `if SPD_invariant(A): MatSetOption(A, MAT_SPD, T) -> ...; MatSetOption(A, MAT_SPD_ETERNAL, T)`,
  only recovers the PC choice (ILU->ICC, about 1.15x per the README flag arm), not CG. Listed for completeness.

## Recommended next step

1. **PetIGA Poisson3D (-iga_elements 128, degree 1) and Laplace (-iga_dim 3 -iga_elements 96)**: build with
   reactant-clang plus `-include tessera_petsc.h` and a one-line redeclaration of `IGAComputeSystem`
   carrying `tessera_guarantees("SPD(A)")`, linked against the prebuilt `libpetiga.so`. This is
   structurally identical to the bench_kspsolve setup, so it should work today. Expected 1.3-1.5x end-to-end
   and 1.8-2.0x in the solve.
2. **libMesh soe_ex4/soe_ex6 as the G demo** (default path diverges; the human fix and the Tessera fix converge,
   2.9-7.2x). This needs Tessera support for C++ member-function ops on libMesh's `LinearImplicitSystem::solve`
   and a fact route from the assembly callback, so it is the harder but more compelling showcase.
