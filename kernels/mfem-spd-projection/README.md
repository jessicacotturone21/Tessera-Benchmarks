# MFEM SPD → Cholesky at fe_pos.cpp: what it is worth on the function

[../mfem-dense-matrix](../mfem-dense-matrix) (`mfem_spd_factor.cpp`) measured the factorization alone: Cholesky is about
2x faster than LU at n = 27–125. This benchmark measures the rewrite where it would apply, on the MFEM function that holds the call site,
`PositiveFiniteElement::Project(fe, Trans, I)` in `fem/fe/fe_pos.cpp`:

```cpp
mass_integ.AssembleElementMatrix(*this, Trans, pos_mass);         // SPD
mass_integ.AssembleElementMatrix2(fe, *this, Trans, mixed_mass);
DenseMatrixInverse pos_mass_inv(pos_mass);        // -> (pos_mass, true)
pos_mass_inv.Mult(mixed_mass, I);
```

| arm | source |
|---|---|
| stock | `src/fe_pos.stock.cpp`: MFEM's `fem/fe/fe_pos.cpp` as it is |
| manual | `src/fe_pos.manual.cpp`: the same file with only `, true` added to that constructor call |

Both are compiled with MFEM's flags (g++ -O3 -std=c++17); the driver and the rest of libmfem.a are shared.

```
./build.sh                         # warns if MFEM's fe_pos.cpp has changed since it was copied
./run.sh [rounds] [seconds]
```

## Results (2026-09-30, from the original README)

ns per Project call, 3 alternating rounds:

| p | n | stock | manual | ratio |
|---|---|---|---|---|
| 1 | 8 | ~9,100 | ~8,800 | 1.03x |
| 2 | 27 | ~69,800 | ~68,100 | 1.02x |
| 3 | 64 | 1.33–1.47M | 1.21–1.35M | ~1.0–1.1x (noisy) |
| 4 | 125 | ~2.69M | ~2.54M | 1.06x |

`sum|I|` agrees to roundoff. The factorization's 2x shrinks to 2–6% of the function, because assembling the two mass
matrices dominates. And `GridFunction::ProjectGridFunction` calls Project once per element geometry, not per element,
so this is setup work. The other site, `transfer.cpp`'s LOR one, is setup work too, and it materializes the inverse,
where Cholesky loses above n ≈ 27.

**Not done through Tessera.** A fact stated on a statement must still name a pointer ("'pos_mass' is not a pointer"),
and `pos_mass` is a stack DenseMatrix. Doing it through Tessera needs two things:

- Tessera must accept a fact on an object variable. The marker already receives `&var`, and the property walk would
  attach the fact to values loaded from that address.
- The DenseMatrixInverse constructor needs a `tessera_op`.
