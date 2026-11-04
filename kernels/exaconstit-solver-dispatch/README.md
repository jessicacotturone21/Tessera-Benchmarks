# ExaConstit solver dispatch: GMRES → CG when the material tangent is symmetric

```
if symmetric(C), exa.solve(C, b, x, pa, m, t) -> exa.solve_cg(C, b, x, pa, m, t)
```

`exa.solve` is GMRES(30), `exa.solve_cg` is CG. ExaConstit defaults to CG (`src/options/option_parser_v2.hpp:592`), but
nothing checks the symmetry CG needs. The guard turns that unchecked assumption into a checked dispatch: 15
comparisons on the 6x6 tangent C, which clang folds into two vector compares and one branch.

**The operator is ExaConstit's, not a model of it.** `src/exaconstit_pa_kernels.c` transcribes TransformMatGradTo4D
(`assembly_ops.hpp:489-579`), AssembleGradPA (`mechanics_integrators.cpp:439-544`) and AddMultGradPA (`:628-666`), the
Jacobian action, keeping their loop structure, index expressions and RAJA layouts. Added on top: a structured hex8
mesh with its gather/scatter, hex8 shape derivatives at 2x2x2 Gauss points, and a z = 0 essential BC. Both solvers are
preconditioned with ExaConstit's own Jacobi smoother (a transcription of AssembleGradDiagonalPA). Both stop on the
true residual, ‖b − Ax‖ ≤ tol‖b‖.

**The premise is checked, not assumed.** `--verify` probes xᵀAy − yᵀAx on the real operator. With C symmetric the
asymmetry is 3.9e-15 (round-off); with C asymmetric (2.8e-2) it is 6.6e-2. So A is symmetric exactly when C is.

**Arms.** Both are the same MLIR fixture, `src/exaconstit_solve_bench.mlir`, through different pass pipelines:

- `rw`: `-parse-optimization-rules -tessera-apply-pdl -tessera-lower-guards -tessera-to-llvm`;
- `base`: `-tessera-to-llvm` alone, which drops the rules.

Kernels and support code are compiled once and linked into both, with no LTO, so nothing but the rewrite can differ.

```
./build.sh [--verify-ir]     # checks rw calls exa_solve_cg behind 15 fcmps, base never does
./run.sh [rounds] [n ...]    # default 3 rounds, n = 6 10 14 (n³ hex8 elements)
```

## Results

ms per solve, 3 reps, tol 1e-8, Jacobi-preconditioned (from the original README, 2026-09-30):

| elements | ndof | symmetric C | rw | base | speedup |
|---|---|---|---|---|---|
| 6³ | 1029 | yes | 16.3 | 30.8 | 1.89x |
| 6³ | 1029 | no | 32.7 | 30.7 | 0.94x |
| 10³ | 3993 | yes | 119.5 | 232.3 | 1.94x |
| 10³ | 3993 | no | 231.0 | 232.7 | 1.01x |
| 14³ | 10125 | yes | 463.4 | 1037.6 | 2.24x |
| 14³ | 10125 | no | 1007.0 | 1037.8 | 1.03x |

Operator applies to converge: CG 85/138/192, GMRES(30) 156/249/404. Three paired rounds at 10³: 1.93x median when
symmetric, 1.02x when not. The asymmetric rows are the control. The guard fails, both arms run GMRES, and their
checksums are identical. A 2026-10-30 smoke run after the move gave 1.91x and 1.00x at 6³.

**Why it works, unlike [../exaconstit-symmetric-btcb](../exaconstit-symmetric-btcb):** the payoff is structural. CG
keeps 3 vectors. GMRES(m) keeps m + 1 and orthogonalizes against all of them, which costs O(m²·ndof) per restart cycle
on top of the applies. One 15-comparison check is amortized over a whole solve. Preconditioning barely changed the
result (unpreconditioned it was 1.96/1.93/2.52x), so the win is not an artifact of an ill-conditioned system.
ExaConstit's own default preconditioner is BoomerAMG; with it the gap would likely be smaller.

**History.** An earlier version reported 34–76x using a hand-built 1D bar-element operator. Those numbers are retired.
The gap came from the operator, not from the missing preconditioner.

**Modelling choice.** One 6x6 tangent is shared by every quadrature point: a single material region in a uniform
state, which is real for an elastic step. That makes `symmetric(C)` exactly sound for the whole operator. In a real
run the tangent varies from point to point, and relaxing this needs a predicate over an array, which Tessera does not
have.
