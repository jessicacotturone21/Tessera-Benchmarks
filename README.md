# Tessera benchmarks

Tessera is a framework that rewrites calls to library functions using facts about the program that the compiler cannot
work out alone. Typical facts: "this matrix is SPD", "this coefficient is affine", "this vector is sorted". Ideally, a library
author annotates the library's header once, with a rule and the annotations it matches. A user states one fact, or the
library states it for them. The rewrite then picks the library's faster path.

Each benchmark here builds a program at least twice: once with the fact and once without. The same compiler
(reactant-clang) and flags are used for both, so the speedup comes only from the rewrite.

## Layout

```
env.sh          where the toolchain and the libraries live; edit this on a new machine
annotations/    the library-side annotations (rules, tessera_op, facts in headers), as patches
applications/   real programs, timed end to end
kernels/        one function, or a faithful reproduction of one
demos/          small programs written to show a mechanism (cross-library facts, sorted)
reconnaissance/ survey of further rewrite sites; speedups there are emulated with options, not Tessera builds
```

Every benchmark folder has the same shape:

```
README.md   what the rule is, why the fact holds, the results, caveats
build.sh    builds every arm into build/ and checks the rewrite fired
run.sh      times the arms; writes results/<date>.txt
src/        the sources; where a fact is stated in the program, one copy without it and one with it
results/    the measurements the README quotes
```

Where the program states the fact itself, the arms are separate files, so `diff` shows every annotation:
`<prog>.c` / `<prog>.tessera.c`, and `<prog>.manual.c` for the rewrite done by hand. `build.sh` checks that the copies
differ only in those lines. Where the fact and the rule are in a library header, the program has one copy. The arms
then differ only in a `-D` define, and the header is in `annotations/`.

Arm names used throughout: `rcbase` is reactant-clang without the annotations (the control), `tessera`/`annotated` is
with them, `gxx` is g++ (it shows rcbase is not slow), and `manual` is the rewrite made by hand. Speedups are rcbase ÷
annotated unless a table says otherwise. All runs are single-threaded and pinned to one core of a shared 192-core
machine, so treat small differences (under about 3%) as noise.

## Results at a glance

**End to end.** Whole programs, or the program's own timer around its main phase.

| benchmark | rule (fact) | result |
|---|---|---|
| [petsc-bench-kspsolve](applications/petsc-bench-kspsolve) | SPD(A): KSPSetOperators → + MAT_SPD, KSPCG | KSPSolve 1.6–2.1x over nothing declared, 1.4–1.9x over PETSc's file as shipped (hand-set MAT_SPD), n = 64–160 |
| [petsc-ksp-tutorials](applications/petsc-ksp-tutorials) | same rule, PETSc's ex2/ex54/ex55/ex56 | ex2 2.6–6.7x, ex54 3.1–8.2x, ex55 4.0–12.3x; ex56 0.9–1.1x (CG needs more iterations) |
| [mfem-quadrature](applications/mfem-quadrature) | constant coefficient / source, stated by MFEM's integrator constructors → fewest exact Gauss points; MFEM's programs unmodified | MFEM ex1 1.1–2.7x, ex26 1.3–1.4x, ex14 1.1–1.3x, mg-abs-l1-jacobi 1.2–2.0x (wall time); same solutions |
| [gawk-pow-to-sqrt](applications/gawk-pow-to-sqrt) | value guard y == 0.5: mpfr_pow → mpfr_sqrt | gawk -M: 7x / 11x / 26x at 53/256/1024 bits; 1.0x when the guard fails |
| [sollya-interval-mul](applications/sollya-interval-mul) | bounded, non-empty intervals: sollya_mpfi_mul → mpfi_mul | supnorm test (check015) 1.17x; the other 9 test scripts 0.99–1.02x |
| [petiga-poisson3d](applications/petiga-poisson3d) | SPD(A), stated in PetIGA's header | KSPSolve 1.54–2.19x, whole program 1.24–1.50x (96³, 128³) |
| [three-library-interop](demos/three-library-interop) | PETSc + LAPACK + MPFR rules in one program | 1.79x total (PDE 2.97x, dense solve 1.16x, MPFR 0.95x) |
| [imagemagick-emboss-sparse](applications/imagemagick-emboss-sparse) | mostly-zero kernel (checked per call): MorphologyApply → MorphologyApplySparse, a variant added to the library | SPEC imagick's emboss 17.7x, byte-identical; dense convolutions 1.0x |
| [hypre-amg-zero-guess](applications/hypre-amg-zero-guess) | smoother starts from u = 0 (checked per call): l1-Jacobi sweep without A·u | AMG-PCG solve 1.12–1.15x (1.16–1.19x on a quieter machine), same iterations and residuals |
| [stochastic-heat2d-banded](applications/stochastic-heat2d-banded) | nonzeros within a band (bandwidth checked per call): r8mat_fs (dense Gaussian elimination) → LAPACK dgbsv | Burkardt's stochastic_heat2d 4.5x; manual (bandwidth known, no check) 9.0x, the per-call check is the gap |

**Kernels and parts of programs.** Faster where the rewrite applies; less, or nothing, once the rest of the program
is counted.

| benchmark | the part that is faster | the whole |
|---|---|---|
| [exaconstit-solver-dispatch](kernels/exaconstit-solver-dispatch) | symmetric(C): GMRES → CG on ExaConstit's PA operator, 1.9–2.2x per solve | 1.0x when the guard fails (control) |
| [exaconstit-defgrad](kernels/exaconstit-defgrad) | 3x3 Mult/MultAtB → MFEM kernels: CalcIncrEndDefGrad 1.03x (1.37x with the old helper rules) | ExaConstit's whole material step 1.08–1.12x |
| [mfem-dense-matrix](kernels/mfem-dense-matrix) | Invert → CalcInverse 3.5x at 3x3; Cholesky vs LU ~2x; standalone defgrad loop 4.8x with the old rules | microbenchmarks; 1.07x on the defgrad loop with today's rules |
| [mfem-spd-projection](kernels/mfem-spd-projection) | DenseMatrixInverse(M, spd=true): factorization ~2x | PositiveFiniteElement::Project 1.02–1.06x |
| [ridge-regression](demos/ridge-regression) | SPD from gram.h: dgesv → dposv, solve 1.43–1.68x | 1.14x (forming VᵀV dominates) |
| [libmesh-dual-coeffs](kernels/libmesh-dual-coeffs) | SPD: lu_solve → cholesky_solve, up to 1.25x for 2–3 node elements | 0.9–1.0x for larger elements; not run inside a mortar solve |
| [mpfr-rewrites](kernels/mpfr-rewrites) | mul(x,x) → sqr up to 1.27x; div by 2^k → div_2si 50–500x (gcc -O0 ceilings) | the nested-producer rules do not fire with the current plugin (see its README) |
| [lapack-inverse-to-solve](kernels/lapack-inverse-to-solve) | inv(A)·b → solve(A, b): 2.5–2.8x headroom, gcc only | not expressible through Tessera yet |
| [sorted-vector-lookup](demos/sorted-vector-lookup) | sorted(this): linear contains → binary search, 13–1760x per lookup | an algorithm change on a toy library: an illustration, not a speedup claim |
| [opencv-levmarq-cholesky](kernels/opencv-levmarq-cholesky) | JᵀJ + λD is SPD (symmetry checked, Cholesky with SVD fallback): cv::solve SVD → Cholesky in OpenCV's Levenberg-Marquardt | cv::LevMarq end to end: 1.2–1.3x (6 unknowns), 4.7–5.1x (20), 13–16x (50), 16–30x (160–400) |
| [psi4-exchange-syrk](kernels/psi4-exchange-syrk) | same operand twice (checked per call): C_DGEMM(A, Aᵀ) → dsyrk in Psi4's exchange build | the K product 1.77–1.87x, the exchange step 1.15–1.20x (one thread); no gain at 8 threads |
| [graphviz-neato-uniform-bfs](applications/graphviz-neato-uniform-bfs) | one edge length (checked; the check hoisted out of the all-pairs loop): dijkstra_f → BFS, shortest paths 2.5–13x per call, 4.7–13x hoisted (= manual) | neato 1.00–1.02x (the stress layout dominates); identical layouts; the hoist needs one `restrict` in stress.c |
| [opencv-mcc-box-filter](applications/opencv-mcc-box-filter) | constant or rank-1 kernel (checked per call, or memoized on the kernel's bytes): filter2D → boxFilter / sepFilter2D, frames loop 2.3–2.8x (box), 1.5–2.0x (rank 1), 1.0x (general) | OpenCV's MCC detector 1.07x; hoisting the check is blocked by cv::InputArray |
| [ols-conditional-guarantee](demos/ols-conditional-guarantee) | FullColumnRank(X) + a conditional guarantee on dgemm ⇒ SPD(XᵀX): dgesv → dposv in the paper's OLS; derived 1.60–1.79x vs stated SPD(G) 1.53–1.82x over rcbase | same residuals; five controls keep dgesv (no fact, no restrict, no noescape, beta = 1, X Xᵀ) |
| [heat-factor-hoisting](demos/heat-factor-hoisting) | unchanged matrix in a time loop: dgesv → pure factor + solve, and tessera-hoist-invariant moves the copy and the factorization out of the loop; 8.3–12.4x over rcbase | our own 1-D heat program; controls that change the matrix keep the factorization in the loop, 0.90–1.27x (Cholesky vs LU) |
| [container-mechanisms](demos/container-mechanisms) | our own C container library: sorted → binary search, a hoisted is_sorted check, a conditional guarantee on set intersection, heap max, a hoisted index build; 3.3–138x over rcbase | synthetic programs that exercise the mechanisms, not an application claim; every control 0.98–1.02x, except a check that cannot leave the loop (0.27–0.36x) |

**Negative results, kept on purpose.** These are the ExaConstit element kernel
([exaconstit-symmetric-btcb](kernels/exaconstit-symmetric-btcb)), MFEM's RAP "fusion" ([mfem-dense-matrix](kernels/mfem-dense-matrix)),
PETSc's ex56, and [polynomial-certify](demos/polynomial-certify), which is unchanged end to end. The rewrites that hold
up end to end change the algorithm: GMRES → CG, fewer quadrature points, pow → sqrt. The ones that only remove overhead
from a small kernel shrink to a few percent once the rest of the program runs.

## Running

```
$EDITOR env.sh      # set the paths that differ on your machine
cd applications/petsc-bench-kspsolve
./build.sh          # builds every arm, prints which solver each runs / which calls were rewritten
./run.sh            # times them; results/<date>.txt
```

Requirements: reactant-clang with the Tessera passes (see `env.sh`), and the libraries `env.sh` names with the patches in
`annotations/` applied. Some benchmarks build a library from source (gawk, Sollya); the rest link prebuilt ones.
