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

`results/2026-09-30.txt` (medians of 5; `results/2026-09-29.txt` is the same run a day earlier and agrees to within
noise):

| | n | stripped → tessera | manual (as shipped) → tessera | iterations (stripped / tessera) |
|---|---|---|---|---|
| ex2 | 100, 200, 300 | 2.57x, 6.28x, 6.70x | 2.15x, 6.56x, 6.44x | 84/58, 342/111, 561/166 |
| ex54 | 99, 199, 299 | 3.12x, 6.62x, 8.22x | 2.86x, 6.05x, 7.53x | 126/76, 537/152, 899/208 |
| ex55 | 70, 141, 211 | 3.96x, 10.10x, 12.28x | 3.94x, 10.62x, 10.00x | 253/107, 1281/218, 2298/329 |
| ex56 | 14, 23, 30 | 0.91x, 1.07x, 0.99x | 1.07x, 1.06x, 1.01x | 30/37, 55/62, 69/80 |

Tessera matches manual+cg in every case. On the three 2D problems, GMRES(30) needs 1.4–7x as many iterations as CG,
and the gap grows with the problem size. That, plus CG's cheaper iteration, is where the large factors come from. **ex56 is the counterexample:** with its ICC preconditioner, CG takes more
iterations than GMRES on 3D elasticity, so there is nothing to gain. The SPD fact is true, and the solver PETSc picks
for it is simply not faster here.

Not included: ex18, until handle facts can pass through MatPermute.
