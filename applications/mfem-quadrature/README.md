# MFEM: exact quadrature with the fewest points

MFEM's default integration rules pad the order so that they are accurate on general trilinear hexes, whose Jacobian is
rational. On an affine mesh with constant coefficients, fewer Gauss points integrate the forms exactly. MFEM's own
header says when an integrator's coefficient is constant, and the two rules in `src/tessera_quadrature.hpp` then set
the smallest exact rule on it before MFEM adds it. MFEM's examples and miniapps are compiled as MFEM ships them.

```c++
#pragma optimize "if affine_coefficient(i) && quad.affine_hexes(f) != 0, mfem.add_domain_integrator(f, i) -> quad.use_exact_rule(i, f); mfem.add_domain_integrator(f, i)"
#pragma optimize "if constant_source(i) && quad.affine_hexes_lf(b) != 0, mfem.add_domain_lf_integrator(b, i) -> quad.use_exact_lf_rule(i, b); mfem.add_domain_lf_integrator(b, i)"
```

Each rule needs one fact and one check:

| | stated or checked by | holds when | rewrite |
|---|---|---|---|
| `affine_coefficient(i)` | MFEM, on the integrator, at compile time | `MassIntegrator`/`DiffusionIntegrator` built from a `ConstantCoefficient`, or with no coefficient and no rule (`ir == 0`) | order 2p + 1 (p + 1 points per direction) instead of MFEM's 2p + 2 / 2p + dim − 1 |
| `constant_source(i)` | MFEM, on the integrator, at compile time | `DomainLFIntegrator` built from a `ConstantCoefficient` | order p instead of 2p |
| `quad.affine_hexes(f)` | the rule's helper, at run time | every element is a hexahedron, and an affine image of the reference cube | |

The facts are on new inline `ConstantCoefficient&` constructor overloads, which delegate to MFEM's existing
constructors (`../../annotations/mfem.patch`). C++ picks them whenever the coefficient's type is `ConstantCoefficient`,
so the program states nothing. An integrator built from a `FunctionCoefficient` has no fact, and its add is left alone.

The mesh check and the new rule are three small helpers in `src/tessera_quadrature.hpp` that call MFEM's own
functions: `Mesh::GetNumGeometries`, `Mesh::GetTypicalElementGeometry`, `Mesh::IsAffine` (added by the patch: a
trilinear hex, MFEM's usual "linear" mesh, need not be affine), and `IntegrationRules::Get`.

Gauss–Legendre with n points per direction is exact to degree 2n − 1. That makes every rewrite exact: the solutions
agree to solver tolerance, and in the examples the iteration counts match. mg-abs-l1-jacobi's counts differ (47 vs 45
at p = 2 on one rank, up to 60 vs 47 on eight) with the same L² error to every printed digit at p = 1–2: its smoother is |A|·1, computed by `AbsMult` from the partially
assembled operator's values at the quadrature points, and a sum of absolute values there depends on the points even
though A does not.

## Programs and arms

| program | what |
|---|---|
| `ex1`, `ex14`, `ex26` | MFEM's examples (Poisson; DG diffusion; multigrid Poisson) |
| `mg-abs-l1-jacobi`, `abs-l1-jacobi` | MFEM's `miniapps/diag-smoothers` (MPI), with their shared `ds-common` |

Each is `src/<prog>.cpp`, the program as MFEM ships it, in every arm; the arms differ only in the `-D` defines that turn
the annotations on. No program has a line added.

A fact is on one integrator, from the call that built it, and reaches the add through whatever code is in between.
Where several integrators reach one add, the fact holds there only if every one of them has it:

- `ds-common` (`mg-abs-l1-jacobi`'s forms): the compiler merges the `mass` and `diffusion` cases of the miniapp's switch
  into one add. Both integrators have the fact, so that add is rewritten. The Maxwell case adds a `CurlCurlIntegrator`
  (no fact), and its add is left alone. The right-hand sides use `FunctionCoefficient`s, so they keep MFEM's rule.
- `abs-l1-jacobi`: the one add after the switch receives a mass, diffusion or Maxwell (`SumIntegrator`) integrator. The
  last has no fact, so the add is left alone for every `-i`, and both arms run the same code. It is in `run.sh` as a
  control.

```
./build.sh [program ...]     # builds every arm; counts the rewritten adds in each object
./run.sh examples | abs-l1-jacobi | mg-abs-l1-jacobi [rounds]
```

`examples` runs every serial program against MFEM built with `-march=native` and against `$MFEM_NOARCH_DIR` (built
without it), from the same objects. The long modes are resumable; see the top of `run.sh`.

## Results (2026-11-12)

With the facts stated by MFEM's integrator constructors and the programs unmodified; pinned to CPU 64 (8-rank runs to
CPUs 64–71), medians of 3 interleaved rounds, wall time of the whole run, rcbase → annotated.

MFEM's examples, `results/2026-11-12_071742_examples.txt`, MFEM built with -march=native (without it, in brackets):

| program | configurations | speedup | note |
|---|---|---|---|
| ex1 | fichera/beam, p = 1–4, PA | 1.24–1.76x (1.24–2.18x) | largest at p = 2 |
| ex1 | fichera, p = 2–3, sparse | 1.16–1.22x (1.17–1.22x) | |
| ex26 | multigrid, 4 configurations | 1.31–1.37x (1.31–1.38x) | |
| ex14 | fichera/beam, p = 1–4 | 1.02–1.11x (1.02–1.14x) | 1.02x at p = 1 |

Every configuration takes the same number of iterations in both arms, and the solutions agree to 6.5e-8 or better.

Miniapp mg-abs-l1-jacobi, 1 and 8 ranks (`results/2026-11-12_065125_mg-abs-l1-jacobi.txt`): **1.18–1.64x**. On the
**Kershaw** mesh, which is not affine, the check fails and both arms run MFEM's rule: 1.01x. That is the check's cost
and the control. The annotated arm needs fewer multigrid iterations in five of the six affine configurations (35 → 30,
47 → 45, 92 → 88, 39 → 32, 60 → 47), because the AbsMult smoother sums |values| at the quadrature points, so it changes
with the rule; the L2 errors are identical at p = 1–2 and of the same size (1e-10) at p = 4 and 8.

Miniapp abs-l1-jacobi (`results/2026-11-12_060942_abs-l1-jacobi.txt`): **no rewrite**, 0.97–1.05x, as expected. Its
mass, diffusion and SumIntegrator integrators reach one add through a merge, and a fact survives a merge only if every
incoming value has it. (The 2026-10-18 run, 1.17–2.30x, stated a fact before that add which is false under
`-i maxwell`; it is withdrawn.)

The 2026-10-18 runs (an earlier machine, facts stated in each program's own lines) gave ex1 PA 1.22–2.12x, ex1 sparse
1.12–1.19x, ex26 1.33–1.41x, ex14 1.06–1.14x and mg-abs-l1-jacobi 1.18–2.02x.

With partial assembly every CG iteration applies the operator at the quadrature points, so fewer points speed up the
solve itself. With a sparse matrix only assembly is faster, which is why ex1 gains less without `-pa`.

The 2026-10-18 results files also hold `quad_bench`, a program written for this benchmark with per-phase timers and
facts stated about its own `FunctionCoefficient`s. It has been removed: every program here is now MFEM's.

Not included (no results were taken): ex23 and miniapps/solvers/lor_solvers, and the hand-written `_hand` variants of
ex23/ex26/lor_solvers. They are in the attic snapshot.
