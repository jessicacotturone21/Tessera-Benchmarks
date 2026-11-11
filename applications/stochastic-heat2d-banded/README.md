# Banded matrix solved densely: stochastic_heat2d -> LAPACK dgbsv

John Burkardt's `stochastic_heat2d` solves the steady 2D heat equation with a
random diffusivity, by finite differences. `stochastic_heat2d()` builds the
five-point matrix as a dense `n x n` array and solves it with the program's own
dense Gaussian elimination, `r8mat_fs`. Its test program calls it 442 times:
once in test01, and 441 times in test02, a 21 x 21 sweep over two diffusivity
coefficients. Each call has `n = 441` unknowns. The matrix has bandwidth
`nx = 21` below and above the diagonal, but nothing in the program says so.

**Rule** (`src/banded_tessera.h`, injected with `-include` and enabled by
`-DBANDED_TESSERA`). `r8mat_fs` becomes a Tessera op, and a helper replaces
the call:

1. The helper checks the band at run time: it reads every entry, O(n^2), and
   finds the lower and upper bandwidths `kl` and `ku`.
2. If `kl + ku < n/4`, it copies the band into LAPACK band storage and calls
   `dgbsv` (banded LU with partial pivoting).
3. Otherwise, or if `dgbsv` reports a singular matrix, it calls the original
   `r8mat_fs` through a volatile pointer.

There is no fact to state instead of the check. The program `malloc`s the
matrix and writes only the five diagonals. The other entries are zero only
because this `malloc` returns zeroed memory, so a "banded" guarantee on the
builder would not be sound. The run-time check is.

`-DBANDED_SPLIT` gives the amortizable form of the rule. It rewrites the call
into a pure `w = tl.bandwidth(n, a)` followed by `tl.solve_in_band(n, w, a, x)`,
so `tessera-hoist-invariant` can move the check out of a loop that leaves the
matrix alone. In this program the matrix is rebuilt before every solve, so the
check cannot be reused. Hoisting is shown on a derived loop instead:
`src/amortize/repeat_rhs.c` solves the program's matrix (built by its own
`interior()`) for many right-hand sides.

## Arms

- `gxx`: gcc, the program as written.
- `rcbase`: reactant-clang through the Tessera passes, with no annotations.
- `tessera`: the header injected; the check runs on every call.
- `split`: the split rule.
- `manual`: `src/manual.patch` calls `dgbsv` with `kl = ku = nx` and no check
  (`src/manual_band.c`).

Speedup is rcbase / tessera.

## Run

```
./setup.sh   # Burkardt's code, jburkardt-c mirror at afff376e (LGPL there, MIT upstream now): only a patch is kept here
./build.sh   # fails unless the rule fired, the check is hoisted in rhs_hoist, and it is not hoisted in rhs_hoist_change
./run.sh     # results/<date>.txt
```

`BURKARDT_DIR` (default `$ROOT/jburkardt-c`) is where `setup.sh` puts the
source; add it to `env.sh` with the other library trees.

## Results (2026-11-10, arpitj-dev, `taskset -c 10`, 1 BLAS thread, load ~4.7)

Whole program, best of 3:

```
gxx      1.452 s
rcbase   1.471 s
tessera  0.327 s   4.5x
split    0.330 s   4.5x
manual   0.163 s   9.0x
```

Outputs:

- In every arm, the printed means and `umean_data.txt` are identical to gxx's.
- `solution_data.txt` differs from gxx's in 56 lines in every arm, rcbase
  included. Those are values that should be zero, printed as rounding noise
  (`8.7e-20` and similar).
- All 442 solutions at full precision (the `_dump` binaries): the largest
  `|u - u_gxx|` is `5.0e-12` for tessera, split and manual, and `4.2e-12` for
  rcbase. The largest `|u|` is 5.9.

**The check costs about as much as the banded solve.** In the program it is
about 0.37 ms per call (tessera minus manual), roughly half of tessera's time.
The dense solve it replaces costs 3.3 ms. A cache-warm loop measures the check
at only 71 µs, so the in-program figure probably reflects a 1.5 MB matrix,
just rebuilt, that is not in cache; this was not profiled.

Derived loop (one matrix, many right-hand sides), per solve, best of 3:

```
n      rcbase      tessera   hoist     manual    check (tessera - hoist)
121      92 us       53 us     48 us     49 us      5 us
441    2217 us      362 us    291 us    290 us     71 us
1681   122 ms      3774 us   3071 us   2802 us    703 us
```

- **The hoisted check matches manual** at n = 121 and 441, and is 10% slower
  at n = 1681.
- **Kill control** (`-DCHANGE_A`: the loop writes the top-right corner, far
  outside the band). The check stays in the loop, every solve falls back to
  `r8mat_fs`, and the checksum equals rcbase_change's exactly.

## What the hoisting needed

1. `noescape` on the helpers and on `interior()`, which fills the matrix and
   keeps no pointer to it. Without it, the pass assumed the matrix had escaped,
   and that any store in the loop could change it.
2. An early return when `n < 1`. Without it, the pipeline versioned the loop
   body on `n > 0`, which put the calls inside an `if`, where
   `tessera-hoist-invariant` does not look.

## Caveats

- The default pipeline that reactant-clang reports has no
  `tessera-hoist-invariant`. `build.sh` inserts it after `tessera-apply-pdl`
  for the `rhs_hoist*` arms.
- The header uses `tessera_readonly`, not `tessera_unchanged`.
- Toolchain:
  - reactant-clang from Reactant `932c166` (tessera/preserving-properties);
  - Enzyme-JAX `059e8b5e6` (arpitj/tessera-propagation-fixes);
  - OpenBLAS: scipy-openblas32 (prefixed symbols, `-DOPENBLAS_SCIPY_PREFIX`).
- Memoizing the check per matrix would be unsound here. The matrix is freshly
  `malloc`ed for each call, often at the same address, so a cache keyed by
  pointer would go stale; hashing the contents costs as much as the check.
