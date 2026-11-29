# PetIGA Poisson3D: the SPD fact in the library's own header

PetIGA's `IGAComputeSystem` assembles the matrix of the variational problem it is given. For Poisson that matrix is
SPD, and PetIGA's header can say so (`../../annotations/petiga.patch`):

```c
PETSC_EXTERN PetscErrorCode IGAComputeSystem(IGA iga,Mat A,Vec B) __attribute__((tessera_guarantees("SPD(A)")));
```

PETSc's rule ([../petsc-bench-kspsolve](../petsc-bench-kspsolve)) then turns the demo's KSPSetOperators into
MAT_SPD + KSPCG. The demo, `$PETIGA_DIR/demo/Poisson3D.c`, is compiled unmodified in both arms:

| arm | how | solver |
|---|---|---|
| rcbase | `-D'tessera_guarantees(x)='`: the header's fact defined away | GMRES + ILU |
| tessera | as is | CG + ICC |

```
./build.sh
./run.sh [runs] [elements ...]     # default 3 runs, 96 128; -iga_degree 1
```

## Results

`results/2026-11-12_060325.txt` (2026-11-12), pinned to CPU 64, medians of 5, plugin built from Enzyme-JaX
21add01a1390:

| elements | KSPSolve rcbase | KSPSolve tessera | speedup | total rcbase | total tessera | speedup | iterations |
|---|---|---|---|---|---|---|---|
| 96³ | 1.490 s | 0.980 s | 1.52x | 3.326 s | 2.672 s | 1.24x | 37 → 38 |
| 128³ | 5.867 s | 2.725 s | 2.15x | 10.230 s | 6.781 s | 1.51x | 60 → 45 |

The 2026-10-30 run (medians of 3) gave the same: 1.54x and 2.19x for the solve, 1.24x and 1.50x in total.

The reconnaissance emulated this rewrite with `-ksp_type cg -pc_type icc` (`../../reconnaissance/option-runs/petiga_results.txt`)
and estimated 1.34x end to end at 128³; the Tessera build gives 1.51x.

Caveat from the reconnaissance: PETSc 3.18+ clears MAT_SPD when a matrix is reassembled. PetIGA's Poisson.c and
Laplace.c set it before assembly, so the authors' own statement of the fact is silently lost.
