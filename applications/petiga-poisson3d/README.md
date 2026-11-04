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

`results/2026-10-30_034310.txt`, medians of 3, plugin built from Enzyme-JaX 8f7fd6ecd:

| elements | KSPSolve rcbase | KSPSolve tessera | speedup | total rcbase | total tessera | speedup | iterations |
|---|---|---|---|---|---|---|---|
| 96³ | 1.513 s | 0.982 s | 1.54x | 3.348 s | 2.710 s | 1.24x | 37 → 38 |
| 128³ | 5.843 s | 2.664 s | 2.19x | 10.190 s | 6.812 s | 1.50x | 60 → 45 |

The reconnaissance emulated this rewrite with `-ksp_type cg -pc_type icc` (`../../reconnaissance/option-runs/petiga_results.txt`)
and estimated 1.34x end to end at 128³; the Tessera build gives 1.50x.

Caveat from the reconnaissance: PETSc 3.18+ clears MAT_SPD when a matrix is reassembled. PetIGA's Poisson.c and
Laplace.c set it before assembly, so the authors' own statement of the fact is silently lost.
