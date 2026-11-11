# hypre AMG: the first smoothing sweep from a zero vector → no matrix-vector product

```
src/hypre_tessera.h   hypre_ParCSRRelax is the op hypre.relax(A, f, relax_type, relax_times, ..., u, ...);
                      if relax_type == 1 && relax_times == 1, -> tl.relax_zero_guess(...)
par_cycle.c           hypre_BoomerAMGCycle: for each sweep, hypre_ParCSRRelax(A, f, 1, 1, ..., u, ...)
```

LLNL's AMG proxy app (hypre's BoomerAMG as a preconditioner for PCG; part of the ECP proxy apps). On every level of
every V-cycle, smoothing starts from a vector that was just set to zero: the cycle zeroes the coarse levels
(`par_cycle.c`) and PCG clears the fine one. An l1-Jacobi sweep, u += w D⁻¹(f − A u), still computes A·0. On a zero
u it is u = w D⁻¹ f.

The helper checks, when it runs, whether u is all zeros (one pass over u, against a pass over A's nonzeros), and if
so computes u = w D⁻¹ f; otherwise it calls `hypre_ParCSRRelax` unchanged. A check at run time rather than a stated
fact: the call sits in the sweep loop, and only the first sweep of each level starts from zero. hypre's source is
not edited; the header is injected with `-include` and switched on by `-DHYPRE_TESSERA`. AMG is LGPL-2.1, so only
patches are kept here.

| arm | how |
|---|---|
| gxx | the tree's own `par_cycle.c` (gcc) |
| rcbase | `par_cycle.c` through reactant-clang and the Tessera passes, header off (the control) |
| tessera | the same with `-DHYPRE_TESSERA` |
| manual | `src/par_cycle.manual.patch`: the same shortcut written into the cycle, first sweep only (gcc) |

```
./setup.sh    # AMG at 3ada8a1 into AMG_DIR, sequential (no MPI, no OpenMP)
./build.sh    # four drivers, differing only in par_cycle's object
./run.sh      # problem 1 at 80³ and 120³, problem 2 (time-dependent) at 60³
```

## Results (2026-11-10, results/2026-11-10.txt)

Solve-phase CPU time, best of 3, one core. Iterations and final residuals are identical in every arm.

| problem | gxx s | rcbase s | tessera s | manual s | speedup (rcbase ÷ tessera) |
|---|---|---|---|---|---|
| 1, 80³ | 3.75 | 3.77 | 3.26 | 3.22 | 1.15x |
| 1, 120³ | 12.47 | 12.32 | 10.95 | 10.95 | 1.13x |
| 2, 60³ (214 iterations) | 20.69 | 20.88 | 18.67 | 19.46 | 1.12x |

## Caveats

- The machine was loaded (load average 10-11 on 24 cores) during these runs; in quieter runs problem 1 gave
  1.16-1.19x, and problem 2 1.06x for tessera against 1.10x for manual. The helper checks every sweep, not only the
  first, so it can cost slightly more than the hand version.
- AMG's figures of merit include the setup phase, which this doesn't change.
