# PETSc KSP tutorials: the same SPD rule across PETSc's own examples

The rule from [../petsc-bench-kspsolve](../petsc-bench-kspsolve), in PETSc's `petscksp.h`, applied to four of PETSc's KSP
tutorials with nothing added but the fact:

| tutorial | problem | what it tells PETSc by hand |
|---|---|---|
| ex2 | 2D Laplacian, 5-point | `MAT_SYMMETRIC` |
| ex54 | 2D Laplacian, Q1 FEM | `MAT_SPD`, `MAT_SPD_ETERNAL` |
| ex55 | 2D plane-strain elasticity, Q1 | `MAT_SPD`, `MAT_SPD_ETERNAL` |
| ex56 | 3D elasticity, Q1 | `MAT_SPD`, `MAT_SPD_ETERNAL` |

## Arms

For each tutorial `<ex>`:

| arm | source | solver |
|---|---|---|
| stripped | `src/<ex>.stripped.c`: those MatSetOption lines removed | GMRES + ILU |
| manual | `src/<ex>.manual.c`: the tutorial as shipped | GMRES + ICC |
| manual+cg | manual, run with `-ksp_type cg` | CG + ICC |
| tessera | `src/<ex>.tessera.c`: stripped plus one statement, once the matrix will not change again before KSPSetOperators | CG + ICC |
| shipped_tessera | `src/<ex>.shipped_tessera.c`: the tutorial as shipped plus the same statement | CG + ICC |

The fact is one line, `__attribute__((tessera_guarantees("SPD(A)")));`, after `MatAssemblyEnd` in ex2, ex54 and ex55,
and before the KSP setup in ex56. `diff src/<ex>.stripped.c src/<ex>.tessera.c` shows it. ex54, ex55 and ex56 call
KSPSetFromOptions before KSPSetOperators, so in them the rule's KSPSetType overrides any `-ksp_type` on the command line.

```
./build.sh [example ...]        # default ex2 ex54 ex55 ex56
./run.sh [runs] [example ...]   # default 5 runs; ~10k, 40k, 90k unknowns per tutorial
```

The time is from `-log_view`: KSPSetUp + KSPSolve for ex54/55/56, which set up the solver themselves, and KSPSolve
alone for ex2. So it includes the preconditioner's factorization either way.

## Results

`results/2026-11-12_223356.txt` (2026-11-12), pinned to CPU 64, medians of 5. shipped_tessera is the tutorial as
shipped (which already sets MAT_SPD by hand) plus the one Tessera statement. Solve: KSPSetUp + KSPSolve. Whole
program: -log_view's "Time (sec)", PetscInitialize to PetscFinalize (the process takes about 0.7 s more in every arm,
OpenMPI's MPI_Init reading this machine's topology).

| | n | solve: manual (as shipped) → shipped_tessera | whole program: manual → shipped_tessera | solve: stripped → tessera | iterations (manual / shipped_tessera) |
|---|---|---|---|---|---|
| ex2 | 100, 200, 300 | 2.69x, 5.67x, 6.28x | 2.21x, 5.01x, 5.79x | 2.79x, 5.88x, 6.51x | 84/58, 342/111, 561/166 |
| ex54 | 99, 199, 299 | 2.86x, 6.08x, 7.56x | 1.89x, 4.35x, 5.77x | 3.11x, 6.59x, 8.12x | 126/76, 537/152, 899/208 |
| ex55 | 70, 141, 211 | 3.88x, 10.59x, 9.95x | 3.22x, 9.45x, 9.27x | 3.91x, 10.00x, 12.21x | 253/107, 1378/218, 1925/329 |
| ex56 | 14, 23, 30 | 1.05x, 1.07x, 1.00x | 1.03x, 1.04x, 1.00x | 0.90x, 1.07x, 0.99x | 30/37, 55/62, 69/80 |

Seconds for every arm are in the results file. The ex2 n = 100 runs vary by up to 1.8x (the first rounds ran while
another user's job had threads on this chiplet); the medians agree with the earlier run. Earlier runs, solve only:
`results/2026-11-12_204824.txt` and `_055443.txt` (same day) and the 2026-09-29/30 runs on an earlier machine agree to
within a few percent.

tessera and shipped_tessera match manual+cg in every case (times within about 1%, except ex56 n = 23, where all three CG arms vary by 5% between runs). On the three 2D problems, GMRES(30) needs 1.4–7x as many iterations as CG,
and the gap grows with the problem size. That, plus CG's cheaper iteration, is where the large factors come from. **ex56 is the counterexample:** with its ICC preconditioner, CG takes more
iterations than GMRES on 3D elasticity, so there is nothing to gain. The SPD fact is true, and the solver PETSc picks
for it is simply not faster here.

Not included: ex18, until handle facts can pass through MatPermute.
