# Heat equation: factor an unchanged matrix once, not every time step

```
src/tessera_factor.h   lapack.gesv(...) -> f = tl.factor(layout, n, a, lda);      (pure_tessera_op)
                                          r = tl.solve_factored(f, nrhs, b, ldb);
                                          c.free(f); r
src/heat.c             for each step: memcpy(W, A); LAPACKE_dgesv(..., W, ..., u)
```

`src/heat.c` is a program we wrote: implicit (backward Euler) time steps of the 1-D heat equation,
`(I + dt L) u_next = u`, with the matrix stored dense and solved with `LAPACKE_dgesv` every step, as a program
written without thinking about factorization reuse would. `dgesv` overwrites its matrix, so each step copies `A`
into `W` first.

The rule splits the solve into a factorization and a solve with it. `tl.factor` is a pure Tessera op: it only
reads `a` and returns new memory (Cholesky if `a` is exactly symmetric and positive definite, else LU). The
`tessera-hoist-invariant` pass, run after `tessera-apply-pdl`, then moves the copy and the factorization before
the loop (under a test that the loop runs) and the `free` after it, because nothing in the loop changes `A` or
`W`. Each step is left with the O(n²) triangular solves instead of an O(n³) factorization.

## Arms

- `gxx`: gcc, as written.
- `rcbase`: reactant-clang and the Tessera passes, header injected but off.
- `tessera`: `-DTESSERA_FACTOR`, with `tessera-hoist-invariant` added after `tessera-apply-pdl`.
- Controls, both built `rcbase` and `tessera`:
  - `change_a` (`-DCHANGE_A`): the loop writes `A[0]` every step;
  - `two_matrices` (`-DTWO_MATRICES`): the loop alternates between two matrices.
  In both, the factorization must stay in the loop.

## Run

```
./build.sh   # fails unless the factorization leaves the loop in heat_tessera and stays in both controls
./run.sh     # results/<date>.txt
```

`build.sh` adds the pass through `build/opt-hoist.sh` (as in `applications/graphviz-neato-uniform-bfs`) and
writes the evidence, the block of each call in `run()` after the full pipeline, to `results/build-<date>.txt`.

## Results (2026-11-13, results/2026-11-13_020040.txt)

Run with the paper's toolchain (Enzyme-JaX `21add01a1390`, Reactant `25e6791c0ffc`) on the Threadripper: pinned to
CPU 64, 1 BLAS thread, median of 5 runs, arms interleaved; each run waits until CPU 64's chiplet is quiet.

| arm | n, steps | rcbase s | tessera s | rcbase ÷ tessera |
|---|---|---|---|---|
| base | 500, 100 | 0.223 | 0.0212 | 10.5x |
| base | 1000, 50 | 0.739 | 0.0510 | 14.5x |
| base | 2000, 20 | 2.053 | 0.186 | 11.0x |
| change_a | 500 / 1000 / 2000 | | | 0.89x / 1.09x / 1.22x |
| two_matrices | 500 / 1000 / 2000 | | | 0.89x / 1.10x / 1.23x |

Checksums agree with rcbase to a relative difference of 1e-13 to 1e-12 (Cholesky vs LU). gxx and rcbase are within 1%.
The first run on Arpit's VM (2026-11-12, best of 3, `results/2026-11-12.txt`) gave 8.3-12.4x, controls 0.90-1.27x.

## Caveats

- Synthetic: we wrote the program to test the hoisting pass. It is not taken from an application.
- Part of the gain is Cholesky instead of LU, not hoisting: the controls, where nothing moves, show up to 1.23x
  from that alone at the largest size, and 0.89x at the smallest (the symmetry test costs more than it saves).
  (On the VM: 1.27x and 0.90x.)
- The VM run was on a loaded machine (load average 10–11).
- Only `llvm.intr.memcpy` and `free` are recognized as the copy and the release; a library's own copy or
  destroy function would keep the factorization in the loop.
