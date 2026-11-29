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

## Results (2026-11-12, results/2026-11-12_225835.txt)

Pinned to CPU 64, median of 5. Iterations and final residuals are identical in every arm. Solve phase: the proxy
app's own CPU time for the PCG solve. Whole run: wall time of the process (problem generation, AMG setup, the solve);
the binary is built without MPI, so there is no MPI start-up in it.

| problem | | gxx s | rcbase s | tessera s | manual s | speedup (rcbase ÷ tessera) | manual's |
|---|---|---|---|---|---|---|---|
| 1, 80³ (21 iterations) | solve | 0.983 | 0.850 | 0.798 | 0.742 | 1.06x | 1.15x |
| | whole run | 1.880 | 1.747 | 1.701 | 1.640 | 1.03x | 1.07x |
| 1, 120³ (21 iterations) | solve | 3.709 | 3.269 | 3.013 | 2.821 | 1.08x | 1.16x |
| | whole run | 6.872 | 6.440 | 6.208 | 6.000 | 1.04x | 1.07x |
| 2, 60³ (214 iterations) | solve | 6.409 | 5.772 | 5.575 | 5.261 | 1.04x | 1.10x |
| | whole run | 6.502 | 5.863 | 5.668 | 5.353 | 1.03x | 1.10x |

The earlier run of the same day (`results/2026-11-12_053313.txt`, solve phase only) gave 1.02–1.08x.

## Caveats

- Tessera gets about half of the hand version's gain here. The helper checks every sweep, not only the first, so it
  costs more than the hand version. The 2026-11-10 run, on a loaded 24-core VM, gave 1.12-1.15x for tessera, close to
  manual; why the gap to manual is wider on this machine has not been looked into.
- gxx is 12-16% slower than rcbase on this machine (it was equal on the VM). Quote rcbase vs tessera.
- AMG's figures of merit include the setup phase, which this doesn't change.
