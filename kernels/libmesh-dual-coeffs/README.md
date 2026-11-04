# libMesh dual shape coefficients: lu_solve → cholesky_solve, re-derived from a commit

```
if SPD(A), libmesh.lu_solve(A, b, x) -> libmesh.cholesky_solve(A, b, x)
```

`FEGenericBase<Real>::compute_dual_shape_coeffs` (`src/fe/fe_base.C`, used by mortar methods on every interface
element) solves with a Gram matrix of shape functions, which is SPD. libMesh commit `f8c35d3ec4` made this change by
hand. This benchmark reverts the solver call and lets Tessera make it again.

| arm | source |
|---|---|
| gxx, rcbase | `src/dual_coeffs_kernel.C`: the function as it was before `f8c35d3ec4` (`lu_solve`) |
| annotated | `src/dual_coeffs_kernel.tessera.C`: plus `__attribute__((tessera_guarantees("SPD(A)")));` before the solve, and `-DLIBMESH_ENABLE_TESSERA_ANNOTATIONS` for the rule in libMesh's `dense_matrix.h` (`../../annotations/libmesh.patch`) |
| manual | `src/dual_coeffs_kernel.manual.C`: `cholesky_solve` by hand, which is `fe_base.C` today |

The kernel is a free-function copy, so A is reached through a pointer: a statement-level fact must name a handle. The
fact sits inside the loop because `lu_solve` factors A in place, so a fact stated once before the loop would not reach
the second iteration's call.

The driver is built once with g++, and every arm links the same `libmesh_opt.so`. That install lives outside the repo,
at `$LIBMESH_INSTALL` (`../../env.sh`).

```
./build.sh       # checks rcbase calls lu_solve, annotated and manual cholesky_solve
./run.sh [rounds] [seconds per element type]
```

## Results

`results/2026-09-30.txt` (the console log, and each arm's check run; the raw timing file of that run was empty).
Annotated is bit-identical to manual. The solve alone, LU vs Cholesky, on the same matrices:

| element | n | lu/chol |
|---|---|---|
| EDGE2 | 2 | 1.40x |
| EDGE3, TRI3 | 3 | 1.22–1.23x |
| QUAD4, TET4 | 4 | 0.78–0.86x |
| TRI6 … HEX27 | 6–27 | 0.91–0.99x |

Whole kernel call, rcbase → annotated: 1.12–1.25x for EDGE2/EDGE3/TRI3, and 0.93–1.05x for the rest. A 2026-10-30
smoke run after the move agrees in shape: 1.17x on EDGE2, 0.84–0.95x for most larger elements, and annotated equal to
manual throughout.

So the fact is true and the rewrite is what libMesh's developers chose, but at these sizes Cholesky is not reliably
faster than libMesh's LU. Only the smallest (edge and triangle) interface elements gain. This has not been measured
inside a full mortar solve.
