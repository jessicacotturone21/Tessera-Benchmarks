# MPFR microbenchmarks

One rewrite per file, timed in a tight loop at several precisions (the binaries today run 53, 256 and 1024 bits; the
recorded ceilings were taken at the precisions shown):

| file | rule | ceiling recorded in the file (gcc -O0, ns/op) | fires today? |
|---|---|---|---|
| `mpfr_mul_sqr_bench.c` | `mul(rop, x, x) -> sqr(rop, x)` | 1.10x / 1.23x / 0.99x (53/512/4096 bits) | yes |
| `mpfr_pow_sqr_bench.c` | `pow_ui(rop, x, 2) -> sqr(rop, x)` | 1.39x / 1.05x / 1.00x | yes |
| `mpfr_fma_bench.c` | `add(rop, mul(t, x, y), z) -> fma(rop, x, y, z)` | 0.73x / 1.02x / 0.96x (**slower**) | yes |
| `mpfr_div_shift_bench.c` | `div(rop, x, set_ui_2exp(c, 1, k)) -> div_2si(rop, x, k)` | 50.7x (512) / 504x (4096) | **no** |
| `mpfr_mul_shift_bench.c` | `mul(rop, x, set_ui_2exp(c, 1, k)) -> mul_2si(rop, x, k)` | (its comment repeats div_shift's table) | **no** |
| `mpfr_mul_neg_bench.c` | `mul(rop, x, neg(c, set_ui_2exp(one, 1, 0))) -> neg(rop, x)` | 1.07x / 13.1x / 13.0x | **no** |
| `mpfr_add_zero_bench.c` | `add(rop, x, set_ui_2exp(c, 0, e)) -> set(rop, x)` | 1.23x / 1.18x / 1.11x (reactant-clang -O2) | **no** |
| `mpfr_pow2_unrolled_bench.c` | `mul(rop, x, set_ui_2exp(c, 1, k)) -> mul_2si(rop, x, k)`, unrolled | 10.6x (512) / 31.1x (1024) | **no** |
| `mpfr_pow2_probe.c`, `mpfr_simple_mul_sqr.c` | probes: does the rule raise and fire at all | | simple_mul_sqr yes, pow2 no |

`tessera_op` annotations are on MPFR's declarations (`../../annotations/mpfr.patch`); rules are in
`src/tessera_mpfr_rules.h` or in the file itself. The "ceiling" columns compare the two calls written by hand. They are
microbenchmark bounds and not end-to-end numbers. In real programs ([../../demos/polynomial-certify](../../demos/polynomial-certify),
[../../demos/three-library-interop](../../demos/three-library-interop)), the related power-of-two rules change nothing
measurable.

```
./build.sh [benchmark ...]     # three arms each; prints which calls the annotated arm rewrote
./run.sh [rounds] [benchmark ...]
```

## Results

`results/2026-11-12_042506.txt` (2026-11-12), pinned to CPU 64, median ns per op over 5 rounds; speedup = rcbase /
annotated:

| rule | 53 bits | 256 bits | 1024 bits |
|---|---|---|---|
| `mul(rop, x, x) -> sqr` | 1.14x (4.1 → 3.6) | 1.25x (17.5 → 14.0) | 0.98x (103.6 → 105.7) |
| `pow_ui(rop, x, 2) -> sqr` | 1.46x (5.1 → 3.5) | 1.11x (15.4 → 13.9) | 1.01x (107.0 → 106.4) |
| `add(mul(...), z) -> fma` | 0.44x (9.3 → 21.1) | 0.58x (34.4 → 59.8) | 0.53x (162.7 → 305.5) |

The sqr rules gain at low precision and nothing at 1024 bits. fma is about twice as slow at every precision (see
`src/mpfr_fma_bench.c`: it forms the exact double-width product). At 256 bits its final value differs from the other
arms in the last digits (…720 → …754), as expected: fma rounds once where mul then add rounds twice. The four
nested-producer rules (div_shift, mul_shift, mul_neg, add_zero), which do not fire (below), measure 0.87–1.05x: the
annotated arm calls the same functions as rcbase, so that spread is noise and code layout, not a rewrite.

## The nested-producer rules no longer fire

Every rule whose pattern nests a call that produces an operand (`set_ui_2exp(...)` inside `div`, `mul`, `add`) stopped
firing. In the August builds (kept in the attic snapshot), the annotated objects call `mpfr_div_2si`, `mpfr_mul_2si`,
`mpfr_set` and `mpfr_neg` instead of `mpfr_div`, `mpfr_mul` and `mpfr_add`. Built today (plugin of 2026-10-23), they
call the same functions as rcbase, and a smoke run of div_shift gives 1.00x. The same-operand rules (sqr, fma) still
fire.

Changing `set_ui_2exp`'s annotation from `rop:val=inout` to `rop:val=out` does not bring them back. The cause is
probably in the plugin, perhaps related to the chain-rewrite soundness work (see
[../exaconstit-symmetric-btcb](../exaconstit-symmetric-btcb)), but that has not been checked. Do not quote the
div_shift, mul_shift, mul_neg or add_zero numbers as Tessera results until this is fixed.

Not here: `mpfr_pow2_scale_bench`. Only its generated `.o.mlir` survived, not its source (it is in the attic snapshot).
