# ExaConstit element stiffness Bᵀ C B: a negative result, kept

```
if symmetric(C), exa.btcb(B, C, K, n) -> exa.btcb_sym(B, C, K, n)
```

This models AssembleElementGrad (`mechanics_integrators.cpp:90-150`). There, K += Bᵀ C B is symmetric when C is, so only
the upper triangle needs computing. Flop counts predicted 1.62x. It does not materialize.

The setup matches [../exaconstit-solver-dispatch](../exaconstit-solver-dispatch): the same MLIR fixture
(`src/exaconstit_btcb_bench.mlir`) goes through two pipelines, and the kernels are compiled once.

```
./build.sh [--verify-ir]
./run.sh [rounds] [dof ...]      # default 3 rounds, dof = 8 27 (n = 24, 81)
```

## Results

ns per call, clang -O2 -march=native (2026-09-30, from the original README):

| variant | dof = 8 (n = 24) | dof = 27 (n = 81) |
|---|---|---|
| dense (what MFEM runs) | 253.8 | 2668.7 |
| sparse (B's structural zeros skipped) | 328.7 | 1878.5 |
| sym_v1 (committed: index table) | 575.4 | 2564.0 |
| sym_v2 (triangle innermost + mirror) | 333.4 | 2341.1 |
| sym_v3 (triangle blocked + mirror) | 411.6 | 3459.6 |
| sym_packed (triangle, no mirror) | ~231 | ~1210 |

Against sparse: sym_v2 is 1.12x / 0.93x, sym_v3 0.92x / 0.62x, and sym_packed 1.42x / 1.55x.

The committed kernels through the rule (`results/2026-11-12_050540.txt`, 2026-11-12, pinned to CPU 64, median ns per
call over 5 rounds; rw is the rewritten arm, base the dense one):

| dof (n) | symmetric C: rw | base | speedup | non-symmetric (control): speedup |
|---|---|---|---|---|
| 8 (24) | 651.2 | 616.1 | 0.95x | 0.98x |
| 27 (81) | 9077.7 | 3378.8 | **0.37x** | 1.02x |

The 2026-10-30 run gave the same (0.93x and 0.36x). At dof = 27 the committed v1 kernel, with its run-time index table
and scatter mirror, is almost 3x slower than the dense loop.

**Why it fails.** Bᵀ C B does 3 FMAs per output element against a read-modify-write of that element. That is about
0.4 flop/byte, firmly memory-bound. The triangular loop skips half the arithmetic, but the mirror puts every store
back, and stores are the bottleneck. Blocking the triangle (v3) is worse: rounding down to tiles does more flops (1152
against 900 at n = 24). Contrast Cholesky against LU, a clean 2x ([../mfem-dense-matrix](../mfem-dense-matrix)): potrf
is O(n³) flops on O(n²) data and never touches the other half, so there is no mirror.

The property pays only if the rewrite may also skip the memory traffic and emit K packed (sym_packed). That changes
the output's representation, and downstream code still expects a full n x n K. Expressing it needs a producer +
consumer chain rewrite, which is unsound in the current implementation: `src/bug2_repro_chain.mlir` reproduces the bug.

**Note:** `src/exaconstit_btcb_kernels.c` still has the slow v1 forms (a run-time index table and a scatter mirror).
The v2/v3/packed variants were measured in a scratch directory and are not here. Quote this benchmark only as the
negative result.
