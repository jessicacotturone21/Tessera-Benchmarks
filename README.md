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
run.sh      times the arms; writes results/<date>_<time>.txt
src/        the sources; where a fact is stated in the program, one copy without it and one with it
results/    the measurements the README quotes
```

Where the program states the fact itself, the arms are separate files, so `diff` shows every annotation:
`<prog>.c` / `<prog>.tessera.c`, and `<prog>.manual.c` for the rewrite done by hand. `build.sh` checks that the copies
differ only in those lines. Where the fact and the rule are in a library header, the program has one copy. The arms
then differ only in a `-D` define, and the header is in `annotations/`.

Arm names used throughout: `rcbase` is reactant-clang without the annotations (the control), `tessera`/`annotated` is
with them, `gxx` is g++ (it shows rcbase is not slow), and `manual` is the rewrite made by hand. Speedups are rcbase ÷
annotated unless a table says otherwise. Every number below was measured on 2026-11-12 on one machine (AMD Threadripper
PRO 7995WX, shared), with one toolchain (Enzyme-JaX 21add01a1390, Reactant 25e6791c0ffc) and one protocol (`env.sh`):
single-threaded and pinned to CPU 64 (8-rank and 8-thread runs to CPUs 64–71), each run waiting until that chiplet is
idle, 5 runs per arm with the arms interleaved (3 rounds for MFEM's examples), median reported. Every results file
starts with the versions it was measured with. Treat small differences (under about 3%) as noise. The exception is
[exaconstit-defgrad](kernels/exaconstit-defgrad), whose row still gives its 2026-09-30 numbers: with today's toolchain
its size-guarded rules do not fire.

## Results at a glance

**End to end.** Whole programs, or the program's own timer around its main phase.

| benchmark | rule (fact) | result |
|---|---|---|
| [petsc-bench-kspsolve](applications/petsc-bench-kspsolve) | SPD(A): KSPSetOperators → + MAT_SPD, KSPCG | Tessera on PETSc's file as shipped (hand-set MAT_SPD): KSPSolve 1.23–1.84x, whole program 1.10–1.57x, n = 22–160 |
| [petsc-ksp-tutorials](applications/petsc-ksp-tutorials) | same rule, PETSc's ex2/ex54/ex55/ex56 | over the tutorials as shipped, solve (whole program): ex2 2.7–6.3x (2.2–5.8x), ex54 2.9–7.6x (1.9–5.8x), ex55 3.9–10.6x (3.2–9.5x); ex56 1.00–1.07x (1.00–1.04x; CG needs more iterations) |
| [mfem-quadrature](applications/mfem-quadrature) | constant coefficient / source, stated by MFEM's integrator constructors → fewest exact Gauss points; MFEM's programs unmodified | MFEM ex1 1.2–1.8x, ex26 1.3–1.4x, ex14 1.0–1.1x, mg-abs-l1-jacobi 1.2–1.6x (wall time); same solutions; abs-l1-jacobi 1.0x (the fact is lost at a merge) |
| [gawk-pow-to-sqrt](applications/gawk-pow-to-sqrt) | value guard y == 0.5: mpfr_pow → mpfr_sqrt | gawk -M: 6.8x / 11x / 26x at 53/256/1024 bits; 1.0x when the guard fails |
| [sollya-interval-mul](applications/sollya-interval-mul) | bounded, non-empty intervals: sollya_mpfi_mul → mpfi_mul | supnorm test (check015) 1.09x (1.17x on 2026-09-30, unexplained); the other 9 test scripts 1.00–1.01x |
| [petiga-poisson3d](applications/petiga-poisson3d) | SPD(A), stated in PetIGA's header | KSPSolve 1.52–2.15x, whole program 1.24–1.51x (96³, 128³) |
| [three-library-interop](demos/three-library-interop) | PETSc + LAPACK + MPFR rules in one program | 1.79x total (PDE 2.97x, dense solve 1.19x, MPFR 0.96x) |
| [openblas-linnea](kernels/openblas-linnea) | Linnea's kernel choices as 6 rules on unmodified OpenBLAS (SPD, triangular, diagonal stated; AᵀA from CBLAS codes): dgesv → dposv / dtrtrs / diagonal solve, dgemm → dsyrk / dtrmm / scaling | 5 programs (Linnea's Examples 01–03, triangular, diagonal), 1 thread: 1.3–2.7x, diagonal 65–243x; 16 threads: 1.4–3.9x, diagonal 37–49x |
| [imagemagick-emboss-sparse](applications/imagemagick-emboss-sparse) | mostly-zero kernel (checked per call): MorphologyApply → MorphologyApplySparse, a variant added to the library | SPEC imagick's emboss 39.5x, byte-identical; dense convolutions 1.0x |
| [hypre-amg-zero-guess](applications/hypre-amg-zero-guess) | smoother starts from u = 0 (checked per call): l1-Jacobi sweep without A·u | AMG-PCG solve 1.04–1.08x, whole run 1.03–1.04x (manual 1.10–1.16x and 1.07–1.10x: the helper checks every sweep), same iterations and residuals |
| [stochastic-heat2d-banded](applications/stochastic-heat2d-banded) | nonzeros within a band (bandwidth checked per call): r8mat_fs (dense Gaussian elimination) → LAPACK dgbsv | Burkardt's stochastic_heat2d 12.4x; manual (bandwidth known, no check) 14.2x, the per-call check is the gap |

**Kernels and parts of programs.** Faster where the rewrite applies; less, or nothing, once the rest of the program
is counted.

| benchmark | the part that is faster | the whole |
|---|---|---|
| [exaconstit-solver-dispatch](kernels/exaconstit-solver-dispatch) | symmetric(C): GMRES → CG on ExaConstit's PA operator, 1.9–2.2x per solve | 1.0x when the guard fails (control) |
| [exaconstit-defgrad](kernels/exaconstit-defgrad) | 3x3 Mult/MultAtB → MFEM kernels: CalcIncrEndDefGrad 1.03x (1.37x with the old helper rules) | ExaConstit's whole material step 1.08–1.12x |
| [mfem-dense-matrix](kernels/mfem-dense-matrix) | Invert → CalcInverse 14.6x at 3x3; Cholesky vs LU 1.6–2.1x; standalone defgrad loop 4.8x with the old rules (MFEM with LAPACK) | microbenchmarks; 1.00x on the defgrad loop with today's toolchain, where the size-guarded rules do not fire |
| [mfem-spd-projection](kernels/mfem-spd-projection) | DenseMatrixInverse(M, spd=true): factorization 1.6–2.1x (MFEM with LAPACK) | PositiveFiniteElement::Project 1.15–1.50x (p = 1, 2, 4; p = 3 too noisy to call) |
| [ridge-regression](demos/ridge-regression) | SPD from gram.h: dgesv → dposv, solve 1.44–1.68x | 1.13–1.17x (forming VᵀV dominates) |
| [libmesh-dual-coeffs](kernels/libmesh-dual-coeffs) | SPD: lu_solve → cholesky_solve, the solve alone up to 1.32x for 2–3 node elements | whole kernel 1.15x for EDGE2, 0.86–1.05x for the rest; not run inside a mortar solve |
| [mpfr-rewrites](kernels/mpfr-rewrites) | mul(x,x) → sqr up to 1.25x, pow_ui(x,2) → sqr up to 1.46x (low precision; 1.0x at 1024 bits); fma 0.44–0.58x (slower) | the nested-producer rules (div by 2^k → div_2si, 50–500x as gcc -O0 ceilings) do not fire with the current plugin |
| [lapack-inverse-to-solve](kernels/lapack-inverse-to-solve) | inv(A)·b → solve(A, b): 2.5–2.8x headroom, gcc only | not expressible through Tessera yet |
| [sorted-vector-lookup](demos/sorted-vector-lookup) | sorted(this): linear contains → binary search, 13–1790x per lookup | an algorithm change on a toy library: an illustration, not a speedup claim |
| [opencv-levmarq-cholesky](kernels/opencv-levmarq-cholesky) | JᵀJ + λD is SPD (symmetry checked, Cholesky with SVD fallback): cv::solve SVD → Cholesky in OpenCV's Levenberg-Marquardt | cv::LevMarq end to end: 1.2–1.3x (6 unknowns), 4.8–5.0x (20), 16–18x (50), 19–35x (160–400) |
| [psi4-exchange-syrk](kernels/psi4-exchange-syrk) | same operand twice (checked per call): C_DGEMM(A, Aᵀ) → dsyrk in Psi4's exchange build | the K product 1.73–1.89x, the exchange step 1.21–1.26x (one thread); no gain at 8 threads in an earlier test |
| [graphviz-neato-uniform-bfs](applications/graphviz-neato-uniform-bfs) | one edge length (checked; the check hoisted out of the all-pairs loop): dijkstra_f → BFS, shortest paths 2.5–7.5x per call, 6.5–19x hoisted (= manual) | neato 1.02–1.03x (the stress layout dominates); identical layouts; the hoist needs one `restrict` in stress.c |
| [opencv-mcc-box-filter](applications/opencv-mcc-box-filter) | constant or rank-1 kernel (checked per call, or memoized on the kernel's bytes): filter2D → boxFilter / sepFilter2D, frames loop 2.0–2.2x (box), 1.5–1.8x (rank 1), 1.0x (general) | OpenCV's MCC detector 1.07x; hoisting the check is blocked by cv::InputArray |

**Negative results, kept on purpose.** These are the ExaConstit element kernel
([exaconstit-symmetric-btcb](kernels/exaconstit-symmetric-btcb), 0.37x at 27 nodes), MFEM's RAP "fusion" ([mfem-dense-matrix](kernels/mfem-dense-matrix), 0.89–1.32x with no trend across runs),
PETSc's ex56, and [polynomial-certify](demos/polynomial-certify), which is unchanged end to end. The rewrites that hold
up end to end change the algorithm: GMRES → CG, fewer quadrature points, pow → sqrt. The ones that only remove overhead
from a small kernel shrink to a few percent once the rest of the program runs.

## Running

```
$EDITOR env.sh      # set the paths that differ on your machine
cd applications/petsc-bench-kspsolve
./build.sh          # builds every arm, prints which solver each runs / which calls were rewritten
./run.sh            # times them; results/<date>_<time>.txt
```

`./run_all.sh` runs every benchmark in turn (they share one chiplet, so never two at once), logging each one's output
and exit status; `setsid nohup ./run_all.sh > /dev/null 2>&1 < /dev/null &` keeps it running after you log out.

Requirements: reactant-clang with the Tessera passes (see `env.sh`), and the libraries `env.sh` names with the patches in
`annotations/` applied. The libraries are used as built, and a program compiled by reactant-clang picks up the facts
and rules from the annotated headers. Where the call to rewrite is inside a library, the benchmark compiles that file
(or the whole program: gawk, Sollya) itself. The `setup.sh` scripts fetch and build OpenCV, ImageMagick 6 (with the
sparse variant the rule targets), LLNL's AMG, Graphviz and Burkardt's sources at pinned commits.
