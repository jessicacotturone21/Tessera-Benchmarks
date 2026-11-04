# MFEM: exact quadrature with the fewest points, from declared facts

MFEM's default integration rules pad the order so that they are accurate on general trilinear hexes, whose Jacobian is
rational. On an affine mesh with polynomial data, fewer Gauss points integrate the forms exactly. The program states
what it knows about its data, and the rules in `src/tessera_quadrature.hpp` set the smallest exact rule on each
integrator before MFEM adds it.

| fact (stated by the application) | means | rewrite |
|---|---|---|
| `affine_coefficients(a)` | the next domain integrator added to form `a` is a mass or diffusion integrator whose coefficient has degree ≤ 1, with no rule of its own | order 2p + 1 (p + 1 points per direction) instead of MFEM's 2p + 2 / 2p + dim − 1 |
| `constant_sources(b)` | the next domain integrator added to `b` is a DomainLFIntegrator with a constant source | order p instead of 2p |
| `affine_sources(b)` | ... sources of degree ≤ 1 | order p + 1 |

The rest of each condition is checked at run time by the guard Tessera emits, through MFEM's own queries:

- the mesh has a single element geometry, and it is the hexahedron;
- every element is an affine image of the reference element (`Mesh::IsAffine`, added by `../../annotations/mfem.patch`).

Gauss–Legendre with n points per direction is exact to degree 2n − 1. That makes every rewrite exact: the solutions
agree to solver tolerance, and the iteration counts match.

## Programs and arms

| program | what | fact lines |
|---|---|---|
| `quad_bench` | written for this: −div(κ∇u) + κu = f on a sheared cube, CG + Jacobi, per-phase timers | 4 |
| `ex1`, `ex14`, `ex26` | MFEM's examples (Poisson; DG diffusion; multigrid Poisson) | 2 each |
| `mg-abs-l1-jacobi` | MFEM's `miniapps/diag-smoothers` (MPI), the facts in its `ds-common` | 2 |
| `abs-l1-jacobi` | the other diag-smoothers miniapp: no fact (below) | 0 |

Each is in `src/` twice. `<prog>.cpp` is the program as MFEM ships it (gxx and rcbase arms). `<prog>.tessera.cpp` is
the same file plus the fact lines, `TESSERA_GUARANTEES("affine_coefficients(a)");` (annotated arm). `build.sh` checks
that the two copies differ only in those lines.

Each fact is about the next integrator added to the form, and is stated right before that add, only where it is true
of it. In `ds-common` that is inside the `mass` and `diffusion` cases of the miniapp's integrator switch, not the
Maxwell one. `abs-l1-jacobi` adds whichever integrator the switch picked in one call after it, so no line before that
call is true for every `-i`, and stating one would take changing the program. It has no `.tessera.cpp`, and its arms
build the same source.

```
./build.sh [program ...]
./run.sh phases | examples | abs-l1-jacobi | mg-abs-l1-jacobi [rounds]
```

`examples` runs every serial program against MFEM built with `-march=native` and against `$MFEM_NOARCH_DIR` (built
without it), from the same objects. The long modes are resumable; see the top of `run.sh`.

## Results (2026-10-18)

MFEM's examples, wall time of the whole run, `results/2026-10-18_examples.txt` (native MFEM; noarch is within a few
percent of it):

| program | configurations | speedup | note |
|---|---|---|---|
| ex1 | fichera/beam, p = 1–4, PA | 1.22–2.12x | largest at p = 2 |
| ex1 | fichera, p = 2–3, sparse | 1.12–1.19x | |
| ex26 | multigrid, 4 configurations | 1.33–1.41x | |
| ex14 | fichera/beam, p = 1–4 | 1.06–1.14x | |
| quad_bench | PA p = 1–4 | 1.25–1.94x | |
| quad_bench | sparse p = 1–4 | 1.19–2.20x | |

Miniapp, wall time, 1 and 8 ranks (`results/2026-10-18_mg-abs-l1-jacobi.txt`): mg-abs-l1-jacobi 1.18–2.02x. On the
**Kershaw** mesh, which is not affine, the guard fails and both arms run MFEM's rule: 1.01x. That is the guard's cost
and the control. (`results/2026-10-18_abs-l1-jacobi.txt`, 1.17–2.30x, was measured with a fact stated before
abs-l1-jacobi's one add, which is false under `-i maxwell`; it is withdrawn. The runs used the default diffusion
integrator, so mg-abs-l1-jacobi's facts, now inside the cases, apply to the same code.)

Where the time goes, `results/2026-10-18_phases.txt`, quad_bench (rcbase / annotated per phase):

| config | assemble form | assemble RHS | solve | total |
|---|---|---|---|---|
| PA p = 2 | 2.06x | 3.05x | 2.62x | 2.60x |
| PA p = 4 | 1.64x | 4.23x | 1.23x | 1.23x |
| sparse p = 3 | 1.73x | 6.73x | 1.02x | 1.21x |
| sparse p = 4 | 1.61x | 4.26x | 1.00x | 1.18x |

With partial assembly every CG iteration applies the operator at the quadrature points, so fewer points speed up the
solve itself. With a sparse matrix, only assembly is faster, so the whole run gains 1.2–1.3x.

Not included (no results were taken): ex23 and miniapps/solvers/lor_solvers, and the hand-written `_hand` variants of
ex23/ex26/lor_solvers. They are in the attic snapshot.
