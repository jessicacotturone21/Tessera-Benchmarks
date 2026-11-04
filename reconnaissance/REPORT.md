# Tessera reconnaissance, round 2: real PETSc/MPFR applications and contrast domains

Date: 2026-09-29. Five research agents shared one brief (`BRIEF.md`). It restricts them to library-call rewrites
that depend on a declared or runtime-guarded fact, with no loop fusion or restructuring, and uses the
`val=in`/`val=out`/`val=inout` annotations.

**Status:** only the PETSc group A agent finished. The other four were stopped at about 10:42 by a session usage limit.
- The git-history and MPFR agents had already written their findings files. Those files are complete apart from a final pass.
- The PETSc group B and contrast-domain agents never wrote a findings file. Their results in sections 4 and 5 were recovered from their session logs and are partial.

**Caveats that apply throughout:**
- All PETSc speedups were produced by passing PETSc command-line options that do what the rewrite would do
  (e.g. `-ksp_type cg -pc_type icc`, `-snes_type ksponly`). None of them are Tessera-compiled builds yet.
- Runs were on a shared, heavily loaded 192-core machine, pinned to one core with `taskset`. Treat numbers as indicative.
- The local PETSc is Debian 3.19.6 (`/usr/lib/petscdir/petsc3.19/x86_64-linux-gnu-real`).

## Folder layout (renamed when this folder moved into Tessera-Benchmarks/reconnaissance)

| path | contents |
|---|---|
| `findings/petsc_apps_A.md` | full report, PETSc apps group A (MOOSE, libMesh, PyLith, PISM, Chaste, PetIGA, feenox, ...) |
| `findings/git_history.md` | full report, hand-applied rewrites found in git history (G1-G10, cautionary reverts) |
| `findings/mpfr_apps.md` | full report, MPFR / multiprecision applications and microbenchmarks |
| `findings/sollya.md` | Sollya rewrite sites (read-only code review, 2026-09-30) |
| `option-runs/` | PetIGA and libMesh benchmark scripts and results (`petiga_results.txt`, `libmesh_results.txt`) |
| `mpfr-applications/` | MPFR microbenchmarks (`mpfr_rewrite_micro*.c`, `micro*.c`, `*.txt`) plus the BAGEL and SLEEF gencoef sources (the gawk/fplll builds are not kept) |
| `git-history/dolfin-stokes/`, `git-history/petsc-snes-ex56/`, `git-history/dolfin-navier-stokes/` | git-history reproductions (DOLFIN Stokes, PETSc snes ex56, DOLFIN Navier-Stokes) |
| `petsc-linear-problems/` | PETSc group B tutorial variants (`ts_ex13_linear.c`, `vdiff.c`, ...) |
| `contrast-domains/` | contrast-domain microbenchmarks (PCRE2, GMP, FFTW, igraph, Bareiss) |

The findings files refer to paths such as `scratchpad/bench/...`. Those folders are here as: `bench/` ->
`option-runs/`, `apps_bench/` -> `mpfr-applications/`, `g_stokes/` -> `git-history/dolfin-stokes/`, `g_ex56/` ->
`git-history/petsc-snes-ex56/`, `g_ns/` -> `git-history/dolfin-navier-stokes/`, `petscB/` -> `petsc-linear-problems/`,
`contrast_bench/` -> `contrast-domains/`. Not kept: the agents' brief and raw notes, the source clones (11 GB), the
SLEPc build, extracted .deb packages, the Python venv, every binary and build tree (the gawk/fplll builds), mesh and
ExodusII outputs, and the generated inputs (`contrast_bench/longlines.txt`, `log.txt`).

---

## Headline recommendations

1. **PetIGA (PETSc, SPD).** This is the cheapest real application to try with Tessera today. It has the same shape as `bench_kspsolve`
   and builds in about a minute. The rewrite gives 1.34-1.46x end to end and 1.8-2.0x in the solve.
2. **DOLFIN Stokes, TFQMR -> MINRES (PETSc, symmetric-indefinite + SPD preconditioner).** A real commit with a quoted
   speedup. It builds against local PETSc, and measured 2.10x in KSPSolve and 1.59x end to end. It needs a rule on a C++ constructor.
3. **libMesh soe_ex4/ex6 (PETSc, SPD).** With the hand fix removed, the default solver **fails to converge**. The SPD rewrite
   converges and is 2.8-7.2x faster. Member-function ops are already supported (`this:val=in`). The real gaps are that
   `system.solve()` is a virtual call through a reference, and that the SPD fact comes from the assembly callback, not
   from a handle.
4. **"The problem is linear" (PETSc, a fact other than SPD).** Using `ksponly`/`TS_LINEAR` on linear problems gives about 3x on PETSc
   tutorials by skipping a redundant Newton iteration and reassembly.
5. **Contrast, PCRE2 `NO_UTF_CHECK` ("already validated UTF-8").** This removes quadratic re-validation, from 46x up to
   thousands of times faster. It is a very different domain from PDE solvers.
6. **Contrast, MPFR gawk `x^0.5` -> sqrt** (value-guarded, bit-exact) gives 7-24x end to end. BAGEL pure-call hoisting gives up to 8.5x.

---

## 1. PETSc applications, group A (complete; details in `findings/petsc_apps_A.md`)

| # | App / site | Rewrite | Result |
|---|---|---|---|
| 1 | **libMesh** `systems_of_equations_ex4`, `ex6` | `if SPD(sys): lis_solve -> lis_solve_spd` (CG) | Default GMRES+ILU **diverges** (ex4: DIVERGED_ITS at 5000; ex6: DIVERGED_BREAKDOWN). CG+ICC: **2.8x (ex4), 7.2x (ex6)**. Humans added CG by hand in `48ce7665c4` (2012) and `c0d75c6f1e` (2015). |
| 2 | **PetIGA** Poisson3D / Laplace / Elasticity demos | existing `ksp_set_operators -> ksp_set_operators_spd`; fact via `tessera_guarantees("SPD(A)")` on `IGAComputeSystem` | Poisson3D 128³: **1.34x** end to end (1.81x solve). Laplace 96³: **1.46x** (2.0x solve). Elasticity3D (BAIJ) is slower, a negative control. |
| 3 | libMesh `introduction_ex4` (3D Poisson) | same as 1 | 1.20x end to end, 1.47x solve |
| 4 | libMesh `PetscMatrix::add`, MOOSE subchannel, feenox | `MatAXPY(DIFFERENT/UNKNOWN_NONZERO_PATTERN) -> SAME/SUBSET` when patterns match | not timed (libMesh, MOOSE); feenox is only 2.4% of runtime, rejected |
| 5 | PISM SSAFEM / inverse | MAT_SYMMETRIC-only -> SPD + CG | not built (dependencies) |
| 6 | Chaste `SimpleLinearParabolicSolver` | GMRES+Jacobi -> CG (+ symmetric BCs) | not built |
| 7 | TopOpt_in_PETSc | GMRES smoothers -> Chebyshev, FGMRES -> CG (multi-call) | not timed; hard |

Side findings:
- **PETSc 3.18+ clears `MAT_SPD` when a matrix is re-assembled.** PetIGA's `Poisson.c`/`Laplace.c` set it before assembly, so the
  authors' stated fact is silently lost.
- **Adaptive refinement makes the matrix nonsymmetric.** On libMesh `subdomains_ex1` with hanging nodes, CG diverges. The declared fact has to
  describe the discretization, not just the PDE.

Dead ends: MOOSE and PyLith (solver choices come from input decks and option strings), LaMEM (its product is not a PtAP),
feenox (it already sets these options correctly).

## 2. Git history of hand-applied rewrites (file complete except the final pass; `findings/git_history.md`)

| # | Commit | Rewrite | Reproduced? |
|---|---|---|---|
| **G1** | DOLFIN `7af18fc02e` (2014) | `if symmetric(A) && SPD(P): KrylovSolver("tfqmr") -> ("minres")` | **Yes: KSPSolve 2.10x, whole demo 1.59x** (`git-history/dolfin-stokes/`) |
| G2 | Ratel `b889ea62` (2022), `16878f80`/`b47acd9e` (2024) | set MAT_SPD, then PETSc picks CG for eigenvalue estimates; the hand-coded CG was later removed "as redundant" | not built; small speedup expected |
| G3 | PyLith `4ea6c91cf` (2023) | `if constant_jacobian: + SNESSetLagJacobian(-2)` | not built (hard) |
| G4 | PETSc snes ex56 `9097086b2ec`, `0e75e42f1ce` (2020) | MAT_SPD replaces `-esteig_ksp_type cg` | **Yes: no speedup** (`git-history/petsc-snes-ex56/`) |
| G5 | MOOSE `0bdea4610d` (2026) | reuse preconditioner | not built; heuristic rather than an exact fact |
| G6 | petsc4Foam `7bba69f` | `if symmetric: AIJ -> SBAIJ` | not built (needs OpenFOAM) |
| G7-G10 | SLEPc, Tao pdipm, libCEED, openCARP | various | read from history only |

The file also lists existence proofs (commits where PETSc/SLEPc already dispatch on the fact) and cautionary pairs where a declared fact
turned out to be wrong and was reverted. Those pairs argue for runtime guards and for separating SPD from merely symmetric.

## 3. MPFR and multiprecision (file complete except the final pass; `findings/mpfr_apps.md`)

| # | Site | Rewrite | Result | Bit-exact |
|---|---|---|---|---|
| 1 | **gawk -M** `mpfr.c:1483` | `mpfr_pow(r,x,y)` with y==0.5 at runtime -> `mpfr_sqrt` (value guard) | **7x / 11x / 24x end to end** at PREC 53/256/1024 | yes |
| 2 | **fplll** `nr_FP_mpfr.inl:189` | `fma -> mul; add` (if two roundings are tolerated) | 1.26x (p=128), 1.12x (p=212); output basis identical | per-op no |
| 3 | **BAGEL** `rys_gmp.cc:54` | hoist pure `exp(-T)` out of a 149-iteration loop | 8.5x (nroot=1) down to 1.10x (nroot=40) | yes |
| 4 | mpreal / kv / Boost `pow(x, const)` | 0.5 -> sqrt, -0.5 -> rec_sqrt, 2.0 -> sqr, int -> pow_si | micro 19-298x; pow_si is slower at 4096 bits | yes (guards) |
| 5 | Qalculate, gmpy2, TIDES, CHarm, MPC ... | `sin; cos -> sin_cos` | micro 1.28-1.97x; sites are not hot | yes |
| 6 | TIDES, SLEEF, giac | `sinh; cosh -> sinh_cosh` only if EXP(x) >= 0 | 1.1-2.0x; up to 300x *slower* without the guard | yes |
| 7 | MPLAPACK examples | `if SPD: getrf+getri -> potrf+potri` | not built; about 2x expected | no |
| 8 | BAGEL, MPLAPACK | `div(r,x,set_si(k,n)) -> div_si` | micro 1.4-8.3x | yes |

Negative results (not faster): hypot, fmma, rec_sqrt via ui_div, log10, expm1, exp2/exp10, tan, atan2, `mpfr_dot`.
Side finding: SLEEF `gencoef` phase 2 has a use-after-free (section 4 of the file).

## 4. PETSc applications, group B (partial; recovered from session log)

This agent covered PETSc's own SNES/TS tutorials, deal.II, MFEM's PETSc examples, DOLFINx and SLEPc. It had not written up
rankings or Tessera rules when it stopped. What it measured (1 core, `-log_view`, emulated with options; sources and variants in `petsc-linear-problems/`):

**Fact: the problem is linear (not SPD).** With the default `newtonls`, a linear problem gets a second, redundant
Newton iteration that reassembles the residual and Jacobian.

| program (Debian 3.19 tutorial) | variant | time | speedup |
|---|---|---|---|
| snes `ex13` 3D Poisson, Q2, 24³ | default (newtonls, GMRES+ILU) | SNESSolve 171.7 s | 1x |
| | `-snes_type ksponly` | 60.0 s | **2.9x** |
| | `-ksp_type cg -pc_type icc` only | 155.7 s | 1.1x |
| | ksponly + CG/ICC, or + CG/GAMG | 62.5 s / 62.9 s | 2.7x |
| ts `ex13` 512², 20 steps | default | TSStep 45.5 s (an earlier run: 62.0 s) | 1x |
| | `TSSetProblemType(ts, TS_LINEAR)` added (`ts_ex13_linear.c`) | 15.2 s | **about 3x** |
| | TS_LINEAR + `-ksp_rtol 1e-10` | 47.3 s | about 1x |
| ts `ex45` FEM heat, 256², Q2, 10 BE steps | default | TSStep 74.0 s | 1x |
| | `-snes_type ksponly` | 31.5 s | 2.3x |
| | `-pc_type lu` | 28.0 s | 2.6x |
| | LU + lag Jacobian/PC forever (constant operator) | 8.7 s | 8.5x |
| | ksponly + LU + lag forever | 6.3 s | **11.7x** |
| ts `power_grid/ex6`, 800 steps | default vs ksponly | 13.77 s vs 11.79 s | 1.17x |

- Accuracy check on ts ex13 (`vdiff.c`): the default and TS_LINEAR solutions differ by 0.32% relative. Both differ by about 26% from a
  finer-dt reference, so the TS_LINEAR change is well inside the time-discretization error. The agent had not compared
  iteration counts or tolerances per step, so part of the 3x may come from a different effective stopping point.
- Candidate Tessera rules (my reading, not yet written by the agent):
  - `if linear(F): SNESSetFromOptions(snes) -> SNESSetType(snes, SNESKSPONLY); SNESSetFromOptions(snes)`
  - `if linear(ts): TSSetRHSJacobian(...) -> TSSetProblemType(ts, TS_LINEAR); TSSetRHSJacobian(...)`
  - `if constant_operator: + SNESSetLagJacobian(-2) / SNESSetLagPreconditioner(-2)` (with persists).
  The facts come from the physics (a linear PDE, time-independent coefficients) and must be declared.
- **Not finished:**
  - deal.II step-86 (`assemble_implicit_jacobian` is time-independent, a constant-Jacobian candidate) and MFEM `examples/petsc` were read but not timed.
  - SLEPc 3.19.2 was built against Debian PETSc, but linking `eps/ex13` failed before the LU-vs-Cholesky shift-invert comparison ran.
  - DOLFINx, ExaGO, PERMON, FreeFEM, petsc4Foam and AMReX were cloned or searched but not analyzed.

## 5. Contrast domains, beyond SPD/PDE (partial; recovered from session log)

This agent had not produced a ranking. Its measurements (sources in `contrast-domains/`):

### 5.1 PCRE2: "subject is already valid UTF-8" -> `PCRE2_NO_UTF_CHECK` (strongest contrast candidate)
- In UTF mode, every `pcre2_match` call re-checks the UTF-8 in the subject from the start offset onward. A find-all loop over one
  subject is therefore quadratic. Once the first call succeeds, the subject is known valid, so later calls can pass
  `PCRE2_NO_UTF_CHECK`. The PCRE2 docs sanction this.
- Microbenchmark (`pcre_utf.c`, pattern `[0-9]+`, loop over all matches):

  | subject size | check every call | NO_UTF_CHECK | speedup |
  |---|---|---|---|
  | 10 KB | 1.2 ms | ~0.03 ms | 46x (interp) / 60x (JIT) |
  | 100 KB | 128 ms | 0.3 ms | 464x / 572x |
  | 1 MB | 17.1 s | 2.9 ms | 5,966x / 7,336x |
  | 4 MB | 270 s | 12 ms | 22,065x |
- `pcre2grep -u -o '[0-9]+'` on a 4 MB file of long lines: stock took **94.9 s**, the patched build (`pcre2grep_nocheck.c`) **0.016 s**, with the same match count
  (165,605). **Caveat:** in the same run the stock binary printed "UTF-8 error: 1 byte missing at end" errors, and
  its `-M` run gave 0 matches. This looks like a buffer-boundary issue splitting a multibyte character. Clean up the input and re-run this comparison
  before quoting it.
- Prior art: **PHP** already does this by hand. It caches validity as the `IS_STR_VALID_UTF8` string flag (`Zend/zend_types.h:929`,
  `ext/pcre/php_pcre.c:1261,1468`). **syslog-ng** (`lib/logmatcher.c:313`) and **R** (`src/main/grep.c:818`) also pass
  NO_UTF_CHECK after validating. That is good evidence that the rewrite is sound.
- Other call sites surveyed but not ranked: MariaDB REGEXP/REGEXP_REPLACE (`sql/item_cmpfunc.cc:6390`,
  `item_strfunc.cc`), GLib GRegex, fish, Exim, httpd, POCO, lnav, haproxy, git grep.
- Tessera shape: `pcre2.match(code, s:val=in, len, off, opts, md, ctx)`. A successful match establishes
  `valid_utf8(s)`. Then `if valid_utf8(s): pcre2.match(.., opts, ..) -> pcre2.match(.., opts | PCRE2_NO_UTF_CHECK, ..)`.
  The fact can also be declared on inputs that were validated upstream.

### 5.2 GMP: "division is exact" -> `mpz_divexact` (`gmp_divexact.c`)
| n / d bits | tdiv_q -> divexact |
|---|---|
| 128 / 64 | 1.59x |
| 4096 / 2048 | 2.20x |
| 16384 / 8192 | 2.36x |
| 262144 / 131072 | 1.77x |
| 65536 / 64 | 1.38x |
| 4096-bit / ulong (`_ui`) | 1.57x |

Application sites: Bareiss fraction-free determinant (Lv-00 `mpz_poly_resultant.c`, where the division by the previous pivot is
exact by construction) and yafu (`factor/batch_factor.c`, `nfs/nfs_poly.c`, dividing by a found factor). The end-to-end Bareiss
benchmark (`bareiss.c`) timed out and was never re-run at smaller sizes.

### 5.3 FFTW: "input is real" -> r2c (`fftw_real.c`)
Complex-to-complex on real-valued data vs r2c plus filling in the Hermitian half: 0.92x at n=1K, 1.42x at 16K, 1.51x at 256K and 4M.
No application site was identified yet.

### 5.4 igraph: graph facts (`igraph_sp.c`, igraph built from source)
- **Unit weights -> BFS** instead of Dijkstra: 2.7x (n=10K), 3.2x (n=100K), 3.5x (n=1M, m=5M). Distances identical.
- **Acyclic graph -> DAG shortest paths**: mixed. When most nodes are reachable from the source it is 2.1-2.3x vs Dijkstra and 1.3x vs Bellman-Ford.
  On sparse random DAGs with little reachable, it is up to 30x *slower*, because the topological sort costs O(n+m) while
  Dijkstra stops early. It would need a reachability or density guard.

### 5.5 Not reached
Sortedness (`std::find -> lower_bound`), separable image kernels (`filter2D -> sepFilter2D`), and orthogonal inverse
-> transpose were in the brief but were not investigated before the cutoff.

---

## Suggested next steps
1. Build PetIGA Poisson3D/Laplace with reactant-clang and `tessera_petsc.h`, adding a `tessera_guarantees("SPD(A)")`
   redeclaration of `IGAComputeSystem`. This should work with current Tessera.
2. Add a "linear problem" rule (`ksponly` / `TS_LINEAR` / lag-forever) and benchmark snes ex13, ts ex13 and ts ex45. They are
   PETSc-only, build in seconds, and show a second kind of fact on the same library.
3. Pick PCRE2 NO_UTF_CHECK as the non-PDE contrast (re-run the pcre2grep comparison on clean input first), and use
   MPFR gawk `^0.5` as the value-guarded example.
4. The harder, more compelling items may need Tessera work first. libMesh needs matching on a virtual `solve()` call
   and a way to carry a fact from the `attach_assemble_function` callback. DOLFIN G1 needs a constructor rule that
   matches a constant string operand (not yet checked). Plain C++ member-function ops already work; the agent was wrong
   to list them as missing.
