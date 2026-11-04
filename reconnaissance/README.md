# Reconnaissance: further rewrite sites (not Tessera builds)

A survey, from 2026-09-29, of real applications and other domains where a Tessera-style rewrite would apply. The full
write-up is [REPORT.md](REPORT.md), and the per-topic reports are in `findings/`.

**None of the speedups here come from Tessera-compiled builds.** They come from doing what the rewrite would do by
other means: PETSc command-line options (`-ksp_type cg -pc_type icc`, `-snes_type ksponly`), a reverted or patched
source file, or a hand-written microbenchmark. Treat them as estimates of what a rule could buy, and as candidates for
future benchmarks. Two of them have since become benchmarks: PetIGA ([../applications/petiga-poisson3d](../applications/petiga-poisson3d))
and gawk ([../applications/gawk-pow-to-sqrt](../applications/gawk-pow-to-sqrt)).

| folder | contents |
|---|---|
| `findings/` | reports: PETSc applications (group A), git history of hand-applied rewrites, MPFR applications, Sollya |
| `option-runs/` | PetIGA and libMesh runs with the rewrite emulated by options |
| `git-history/` | reproductions of commits where people made such a rewrite by hand: DOLFIN Stokes TFQMR → MINRES (2.10x KSPSolve, 1.59x whole demo), PETSc snes ex56 (no gain), DOLFIN Navier–Stokes (no gain) |
| `petsc-linear-problems/` | "the problem is linear" in PETSc's SNES/TS tutorials (ksponly / TS_LINEAR: ~3x) |
| `contrast-domains/` | non-PDE microbenchmarks: PCRE2 NO_UTF_CHECK, GMP divexact, FFTW r2c, igraph BFS, Bareiss |
| `mpfr-applications/` | MPFR rewrite microbenchmarks, BAGEL's Rys quadrature, SLEEF gencoef |
