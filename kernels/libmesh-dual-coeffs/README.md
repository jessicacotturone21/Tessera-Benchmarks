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

`results/2026-11-12_045536.txt` (2026-11-12), pinned to CPU 64, median ns per call over 5 rounds. Annotated is
bit-identical to manual, rcbase to gxx, and A C = D to 1e-12 in every arm. The solve alone, LU vs Cholesky, on the
same matrices (it is 54–67% of the kernel):

| element | n | lu/chol |
|---|---|---|
| EDGE2 | 2 | 1.32x |
| EDGE3, TRI3 | 3 | 1.15x |
| QUAD4, TET4 | 4 | 1.08–1.09x |
| TRI6 | 6 | 1.03x |
| QUAD8 … HEX27 | 8–27 | 0.88–0.97x |

Whole kernel call, rcbase → annotated:

| element | n | rcbase ns | annotated ns | speedup |
|---|---|---|---|---|
| EDGE2 | 2 | 148.7 | 129.4 | 1.15x |
| EDGE3 | 3 | 222.0 | 229.0 | 0.97x |
| TRI3 | 3 | 247.5 | 234.9 | 1.05x |
| QUAD4, TET4 | 4 | 348.7, 360.5 | 378.4, 390.9 | 0.92x |
| TRI6 … HEX27 | 6–27 | | | 0.86–0.93x |

So the fact is true and the rewrite is what libMesh's developers chose, but at these sizes Cholesky is not reliably
faster than libMesh's LU, and the whole call loses more than the solve alone suggests. Only EDGE2 gains clearly (the
2026-09-30 run, on an earlier machine, also had EDGE3 and TRI3 at 1.12–1.25x). This has not been measured
inside a full mortar solve.
