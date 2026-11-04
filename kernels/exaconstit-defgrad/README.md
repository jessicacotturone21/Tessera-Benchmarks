# ExaConstit deformation gradient: guarded MFEM rules on ExaConstit's own code

The small-matrix rules of [../mfem-dense-matrix](../mfem-dense-matrix) (`tessera_mfem_dense_rules.hpp`), applied to
ExaConstit's own, unmodified `src/models/mechanics_umat.cpp`, and timed by calling ExaConstit's functions:

```
if a, b, c all 3x3 (2x2), Mult(b, c, a)     -> kernels::Mult(3, 3, 3, b.Data(), c.Data(), a.Data())
if A, B, C all 3x3 (2x2), MultAtB(A, B, C)  -> kernels::MultAtB(3, 3, 3, ...)
                          MultABt(A, A, C)  -> MultAAt(A, C)
if x, y n x n (n <= 3),   y = x; y.Invert() -> CalcInverse(x, y)          DOES NOT FIRE YET
```

Every right-hand side and every condition query is an MFEM function, annotated where MFEM declares it (in ExaConstit's
MFEM fork: `../../annotations/mfem-exaconstit.patch`). The sizes live in the DenseMatrix objects, so the checks run at
run time.

Why Invert does not fire: CalcInverse is out of place and not alias-safe, so it can only replace ExaConstit's
copy-then-invert idiom (`f_beg_invr = f_beg; f_beg_invr.Invert();`). After lifting, the store from `operator=` is
immediately overwritten by Invert() without being read, and tessera-apply-pdl counts that dead store as a use outside
the match.

| arm | `mechanics_umat.cpp` compiled with |
|---|---|
| gxx | mpicxx (g++ 13) |
| rcbase | reactant-clang |
| annotated | reactant-clang, `-DMFEM_ENABLE_TESSERA_ANNOTATIONS -DTESSERA_ENABLE_ANNOTATIONS` |

All arms use `-O3 -DNDEBUG -std=c++17 -march=native -include tessera_mfem_dense_rules.hpp`. The driver
(`src/exa_defgrad_bench.cpp`), libexaconstit.a and ExaConstit's MFEM (no LAPACK, as its install scripts build it) are
built once with g++. The driver builds a SimulationState from an options file (`make_options.sh`: ExaConstit's
`voce_ea.toml` on an N³ hex8 cube, with the material switched to ExaConstit's test UMAT). It then times:

- `CalcIncrEndDefGrad`: the loop with Invert/MultAtB/Mult at each quadrature point;
- `ModelSetup`: the whole UMAT material step, which is the above, then a polar decomposition and Eulerian strains per
  point, the UMAT call, and the stress and tangent writes.

```
./build.sh       # also prints, per function, the size checks and calls in each arm's IR
./run.sh [rounds] [seconds] [N ...]     # default 5 1.0 20 40
```

## Results (2026-09-30)

ns per quadrature point, medians of 5 interleaved rounds, rcbase / annotated:

| | N | MFEM-function rules (`results/..._mfem-function-rules.txt`) | earlier helper rules (`results/..._helper-rules.txt`) |
|---|---|---|---|
| CalcIncrEndDefGrad | 20, 40 | 101.5 → 98.0, 96.6 → 93.4: **1.03x** | 94.7 → 69.3, 95.1 → 69.6: **1.37x** |
| ModelSetup (the whole material step) | 20, 40 | 2562 → 2297, 2311 → 2134: **1.08–1.12x** | 2437 → 2315, 2322 → 2246: **1.03–1.05x** |

A 2026-10-30 smoke run after the move gave 1.05x and 1.13x at N = 20.

Correctness: with today's rules the deformation gradients are bit-identical to rcbase (Invert is untouched, and
kernels::Mult is what MFEM's non-LAPACK Mult runs), and the strains agree to within 3.3e-15 relative. The helper rules
replaced Invert with a closed-form 3x3 inverse, which agrees to within 2.1e-14 relative but not bit for bit.

Reading it:

- The helper version's 1.37x came from replacing Invert's Gauss–Jordan, with its heap-allocated pivot array, by the
  closed form. The current rules cannot do that yet (above), and without LAPACK, Mult/MultAtB are already MFEM's own
  loops, which the rewrite only inlines with fixed sizes.
- The standalone copy of the loop ([../mfem-dense-matrix](../mfem-dense-matrix)) gave 4.8x, against an MFEM with LAPACK
  where every 3x3 product is a dgemm call. Quote that only for an MFEM built with LAPACK.
- ModelSetup spends about 2.3 µs per point, mostly outside these calls: string-keyed quadrature-function lookups,
  DenseMatrix allocations, logger capture. Today's 8–12% comes from the inlined 3x3 products in the polar
  decomposition and strain. Why it exceeds the helper version's 3–5% is not explained: the arms inline those functions
  into ModelSetup differently.
- reactant-clang compiles the rest of ModelSetup about 12% slower than g++ (gxx 2143 vs rcbase 2437 ns at N = 20).
  That is a codegen gap, not something the rules cause. Quote rcbase vs annotated.
