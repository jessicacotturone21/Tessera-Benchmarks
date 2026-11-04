# PETSc SPD rule: the paper study

A controlled re-run of [../petsc-bench-kspsolve](../petsc-bench-kspsolve) and [../petsc-ksp-tutorials](../petsc-ksp-tutorials)
for the paper: matched problem sizes across programs, randomized interleaving, a correctness pass that compares
solutions bit for bit, an equal-accuracy pass, and the data for a roofline. It uses the binaries those two folders
build; it builds nothing itself.

```
../petsc-bench-kspsolve/build.sh && ../petsc-ksp-tutorials/build.sh
./study.py check                                  # untimed: solver used, true residual, residual history, x and b dumped
./study.py time --reps 10 --big-reps 5            # timed, ~2-4 h
./study.py equal --reps 5 --tiers 40k,160k        # timed, every arm stops at the same true-residual reduction (1e-6)
./analyze.py                                      # results/summary/*.csv (standard library only)
python3 figures.py                                # results/figures/*.pdf|png (needs numpy, matplotlib)
```

## Protocol

- Arms: `stripped` (nothing declared: GMRES(30) + ILU(0)), `tessera` (stripped + one `tessera_guarantees("SPD(A)")`
  line: CG + ICC(0)), `manual` (PETSc's file as shipped: GMRES + ICC(0)), `manual+cg` (manual with `-ksp_type cg`).
- Sizes: matched unknown counts, ~10k / 40k / 160k / 640k for every program (+2.5M for bench_kspsolve); see
  `PROGRAMS` in `study.py` for the size parameter each program gets.
- One rank, `OMP_NUM_THREADS=1`, `taskset -c $CPU` (default 60: the quietest L3 domain when the study ran).
- Per (program, size) block: one discarded warm-up run per arm, then 10 rounds (5 at 640k and above, or when one run
  takes more than 60 s); in each round the arms run in an order shuffled with seed 20261103.
- Timed: preconditioner setup + Krylov solve (`KSPSetUp` + `KSPSolve` from `-log_view`; ex2: `KSPSolve`; bench_kspsolve:
  its own timer). Whole-process wall time is logged too.
- All arms run with `-ksp_max_it 100000` (PETSc's default cap of 10,000 is too close to what ex55's baseline needs).
  An arm whose warm-up does not converge within that cap is recorded once (round 0) and not timed; the speedup over it is
  reported as a lower bound.
- Logged per run: iterations, convergence reason, the program's accuracy line, 1-minute load, and how many of the
  other hardware threads sharing the L3 were busy (`l3_neighbours_busy`, in cores).

## Machine ceilings used for the roofline (one core, CPU 76/60, Nov 2026)

| | value | how measured |
|---|---|---|
| clock under load | 5.04 GHz | `perf stat -e cycles` over a 4 s single-core loop |
| peak FP64 | 80.6 GFLOP/s | 16 flop/cycle (Zen 4: two 256-bit FMA pipes) x 5.04 GHz |
| L2 bandwidth | ~145-160 GB/s | triad on 3 x 16 KiB-256 KiB arrays |
| L3 bandwidth | ~100 GB/s | triad on 3 x 8 MiB arrays |
| DRAM bandwidth | ~35 GB/s | triad / read on 3 x 1 GiB arrays |

The probe source is `bw.c` in this folder (`gcc -O3 -march=native -ffast-math bw.c -o bw; taskset -c 60 ./bw <bytes> 2`).

## Results (3 Nov 2026)

- Raw: `results/time_2026-11-03_merged.csv` (bench/ex2/ex54 from the first pass; ex55/ex56 re-timed in full by
  `finish_detached.sh` after the first pass was interrupted), `results/equal_2026-11-03_041018.csv`,
  `results/check_2026-11-03_013854/` (solutions, residual histories, -ksp_view, -log_view per arm).
- Summaries: `results/summary/*.csv`; figures: `results/figures/{speedup,breakdown,roofline}.{pdf,png}`.
- Headline (baseline = same program without Tessera annotations or rules, as in the paper's other evaluations):
  0.90-18.4x (geometric mean 3.5x over 20 points); ex55 at 160k the baseline does not converge in 100,000 iterations;
  Tessera bit-identical to `manual+cg` in 21/21 cases.
- Side note (vs PETSc's files as shipped, which hand-write `MatSetOption(A, MAT_SPD, PETSC_TRUE)`): Tessera inserts that
  call from the declared fact and also selects CG; 1.03-18.0x (geometric mean 3.3x). The hand-written hint alone gives
  0.85-1.22x over the baseline.
