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

## Results (2026-11-12, arpitj-dev, `taskset -c 9`, 1 BLAS thread, best of 3, load 10–11)

| arm | n, steps | rcbase s | tessera s | rcbase ÷ tessera |
|---|---|---|---|---|
| base | 500, 100 | 0.534 | 0.064 | 8.3x |
| base | 1000, 50 | 1.873 | 0.151 | 12.4x |
| base | 2000, 20 | 5.257 | 0.635 | 8.3x |
| change_a | 500 / 1000 / 2000 | | | 0.90x / 1.02x / 1.27x |
| two_matrices | 500 / 1000 / 2000 | | | 0.92x / 1.11x / 1.26x |

Checksums agree with rcbase to a relative difference of 1e-13 to 1e-12 (Cholesky vs LU).

## Caveats

- Synthetic: we wrote the program to test the hoisting pass. It is not taken from an application.
- Part of the gain is Cholesky instead of LU, not hoisting: the controls, where nothing moves, show up to 1.27x
  from that alone at the largest size, and 0.90x at the smallest (the symmetry test costs more than it saves).
- The machine was loaded (load average 10–11); the protocol waits for load < 16 before each run.
- Only `llvm.intr.memcpy` and `free` are recognized as the copy and the release; a library's own copy or
  destroy function would keep the factorization in the loop.
