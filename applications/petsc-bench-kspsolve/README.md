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
| shipped_tessera | `src/bench_kspsolve.shipped_tessera.c`: PETSc's file as it ships plus the same fact (a statement after its MatSetOption lines) | CG + ICC |

`diff src/bench_kspsolve.stripped.c src/bench_kspsolve.tessera.c` is the whole annotation. All arms use reactant-clang
`-O2 -march=native`, the same PETSc headers, and the same `libpetsc.so`. The rewrite changes which PETSc function the
program calls, not PETSc. `build.sh` checks that the copies differ only in those lines, and prints the solver each
arm runs.

```
./build.sh
./run.sh [runs] [n ...]      # default 5 runs, n = 22 34 45 64 100 128 160 (n^3 unknowns)
```

## Results

`results/2026-11-12_224527.txt` (2026-11-12), median of 5 runs, 1 rank, 1 thread, pinned to CPU 64. n = 22, 34, 45
match ../petsc-ksp-tutorials' 10k / 40k / 90k unknowns. Two times: the benchmark's own KSPSolve line (PCSetUp +
KSPSolve), and the whole program, -log_view's "Time (sec)" from PetscInitialize to PetscFinalize. The process takes
about 0.7 s more in every arm, which is OpenMPI's MPI_Init reading this machine's topology (192 threads); the script
records it but does not summarize it.

KSPSolve seconds:

| n | DoFs | stripped | manual (as shipped) | manual+cg | tessera | shipped_tessera | shipped_tessera vs manual | tessera vs stripped | iterations (manual → shipped_tessera) |
|---|---|---|---|---|---|---|---|---|---|
| 22 | 10.6K | 0.0076 | 0.0063 | 0.0051 | 0.0051 | 0.0052 | 1.23x | 1.50x | 13 → 13 |
| 34 | 39.3K | 0.0379 | 0.0310 | 0.0248 | 0.0241 | 0.0242 | 1.28x | 1.57x | 18 → 18 |
| 45 | 91.1K | 0.1039 | 0.0874 | 0.0687 | 0.0686 | 0.0686 | 1.27x | 1.51x | 21 → 22 |
| 64 | 262K | 0.3928 | 0.3445 | 0.2467 | 0.2465 | 0.2470 | 1.39x | 1.59x | 28 → 28 |
| 100 | 1.0M | 2.111 | 1.872 | 1.346 | 1.348 | 1.347 | 1.39x | 1.57x | 41 → 40 |
| 128 | 2.1M | 6.367 | 5.686 | 3.093 | 3.094 | 3.096 | 1.84x | 2.06x | 61 → 46 |
| 160 | 4.1M | 14.24 | 12.77 | 7.303 | 7.292 | 7.288 | 1.75x | 1.95x | 73 → 56 |

Whole program, seconds:

| n | stripped | manual (as shipped) | manual+cg | tessera | shipped_tessera | shipped_tessera vs manual | tessera vs stripped |
|---|---|---|---|---|---|---|---|
| 22 | 0.0157 | 0.0141 | 0.0129 | 0.0130 | 0.0128 | 1.10x | 1.20x |
| 34 | 0.0654 | 0.0574 | 0.0513 | 0.0509 | 0.0508 | 1.13x | 1.28x |
| 45 | 0.1678 | 0.1500 | 0.1307 | 0.1301 | 0.1304 | 1.15x | 1.29x |
| 64 | 0.5759 | 0.5231 | 0.4207 | 0.4271 | 0.4227 | 1.24x | 1.35x |
| 100 | 2.847 | 2.592 | 2.050 | 2.056 | 2.056 | 1.26x | 1.38x |
| 128 | 7.945 | 7.240 | 4.628 | 4.610 | 4.623 | 1.57x | 1.72x |
| 160 | 17.29 | 15.82 | 10.27 | 10.25 | 10.25 | 1.54x | 1.69x |

Over PETSc's file as shipped, Tessera on that same file gives 1.23–1.84x on the solve and 1.10–1.57x on the whole
program; the rest of the program is assembling the 27-point matrix, which the rule does not touch. Earlier runs, solve
only: `results/2026-11-12_205949.txt` (same day, busier machine) gave 1.24–1.80x, and the 2026-09-30 run on an earlier
machine (`results/2026-09-30_n5-45.txt`) 1.19–1.32x at n = 22–45.

The tessera and shipped_tessera arms match manual+cg in every run: same iterations, same error norms, solve times within 1% (3% at n = 34). One fact stated
on FillCOO makes both decisions, MAT_SPD and CG. The SPD flag alone (manual) only changes ILU to ICC, which does the
same arithmetic on a symmetric matrix but keeps half the factor: 1.11–1.15x. Up to n = 100, GMRES converges in under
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
