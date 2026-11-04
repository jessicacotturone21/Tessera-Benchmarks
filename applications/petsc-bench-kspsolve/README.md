# PETSc bench_kspsolve: an SPD fact turns GMRES into CG

```
if SPD(A), petsc.ksp_set_operators(ksp, A, P)
             -> petsc.mat_set_option(A, MAT_SPD, PETSC_TRUE); petsc.ksp_set_type(ksp, KSPCG); petsc.ksp_set_operators(ksp, A, P)
```

The program is PETSc's own benchmark, `src/ksp/ksp/tutorials/bench_kspsolve.c` (PETSc 3.25.6). It solves the 3D
Laplacian on a 27-point stencil and reports the time of PCSetUp + KSPSolve. The matrix is SPD. PETSc's file already
says so by hand with `MatSetOption(A, MAT_SPD, ...)`, so PETSc picks ICC over ILU, but the solver stays GMRES.

The rule is in PETSc's own `petscksp.h` (`../../annotations/petsc.patch`) and is always on. It needs only the fact, one
line on the function that assembles the matrix:

```c
__attribute__((tessera_guarantees("SPD(A)")))
PetscErrorCode FillCOO(Mat A, PetscCtx ctx)
```

SPD is not something a program can cheaply check at run time, so no guard is emitted. The rewrite happens only because
the fact was declared.

## Arms

| arm | source | solver |
|---|---|---|
| stripped | `src/bench_kspsolve.stripped.c`: PETSc's file with the hand-written MatSetOption lines removed | GMRES(30) + ILU(0) |
| manual | `src/bench_kspsolve.manual.c`: PETSc's file as it ships | GMRES + ICC |
| manual+cg | the manual build, run with `-ksp_type cg`: the choice a user can make without editing code | CG + ICC |
| tessera | `src/bench_kspsolve.tessera.c`: stripped plus the one line above | CG + ICC |

`diff src/bench_kspsolve.stripped.c src/bench_kspsolve.tessera.c` is the whole annotation. All arms use reactant-clang
`-O2 -march=native`, the same PETSc headers, and the same `libpetsc.so`. The rewrite changes which PETSc function the
program calls, not PETSc. `build.sh` checks that the copies differ only in those lines, and prints the solver each
arm runs.

```
./build.sh
./run.sh [runs] [n ...]      # default 5 runs, n = 64 100 128 160 (n^3 unknowns)
```

## Results

`results/2026-09-28_n64-160.txt`, KSPSolve seconds, mean of 5 runs, 1 rank, 1 thread, one core:

| n | DoFs | stripped | manual | manual+cg | tessera | tessera vs stripped | vs manual | iterations (stripped → tessera) |
|---|---|---|---|---|---|---|---|---|
| 64 | 262K | 0.432 | 0.382 | 0.264 | 0.265 | 1.63x | 1.44x | 28 → 28 |
| 100 | 1.0M | 2.303 | 2.012 | 1.464 | 1.469 | 1.57x | 1.37x | 41 → 40 |
| 128 | 2.1M | 7.352 | 6.664 | 3.668 | 3.503 | 2.10x | 1.90x | 61 → 46 |
| 160 | 4.1M | 16.41 | 14.27 | 8.281 | 8.346 | 1.97x | 1.71x | 73 → 56 |

`results/2026-09-30_n5-45.txt` repeats this at n = 5–45 (medians). Over manual: 3.61x at n = 5 (4 iterations, where
setup dominates), and 1.19–1.32x at n = 22–45.

The tessera arm matches manual+cg in every run: same iterations, same error norms, times within noise. One fact stated
on FillCOO makes both decisions, MAT_SPD and CG. The SPD flag alone (manual) only changes ILU to ICC, which does the
same arithmetic on a symmetric matrix but keeps half the factor: 1.10–1.15x. Up to n = 100, GMRES converges in under
30 iterations without restarting, so the gain is the cheaper CG iteration. From n = 128, GMRES(30) restarts and
needs more iterations.

## How the fact reaches KSPSetOperators

A Mat is a handle to an object PETSc changes in place, and in `main` it is not even one SSA value: `MatCreate(comm, &A)`
takes A's address, so A lives in a stack slot and every use reloads it. So a guarantee on a pointer a function takes
(FillCOO's A) is a fact about the object from that call on (`tessera.establishes`). `tessera-propagate-properties`
walks back from `KSPSetOperators(ksp, A, A)` to FillCOO, treating loads from the same slot as the same handle. It
passes calls that never see A (KSPCreate, PetscLogStage*, PetscPrintf) and the error checks, and it passes
`MatMult(A, u, b)` because PETSc's header declares MatMult readonly in A. Any other call given A or its slot (for
example `MatDestroy(&A)`) would stop the walk. In that case the rule would not apply.

An alternative placement also works: `__attribute__((tessera_assumes("SPD(A)")));` as a statement just before
`KSPSetOperators` (tried on 2026-10-08; it gives CG + ICC too). The results above use the guarantee on FillCOO.

## Caveats, before quoting

1. **Accuracy is not held equal.** Every arm stops at the default rtol 1e-5 of its own *preconditioned* residual,
   which differs by preconditioner. Final error norms (stripped / tessera): 1.4e-2 / 1.3e-2, 1.6e-1 / 2.6e-2,
   5.4e-2 / 8.8e-2, 4.9e-1 / 9.2e-2. Tessera is more accurate at 3 of 4 sizes and less accurate at n = 128. A
   time-to-equal-accuracy comparison has not been done.
2. n = 160 is noisy on the shared machine (standard deviation about 10%).
3. Single rank only. PETSc's default preconditioner in parallel is block Jacobi + ILU; not measured.
