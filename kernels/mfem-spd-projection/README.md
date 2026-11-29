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

## Results (2026-11-12, results/2026-11-12_140914.txt)

MFEM built with LAPACK (`$MFEM_LAPACK_DIR`), pinned to CPU 64, median ns per Project call over 5 alternating rounds:

| p | n | stock | manual | ratio |
|---|---|---|---|---|
| 1 | 8 | 10,047 | 8,742 | 1.15x |
| 2 | 27 | 89,823 | 66,257 | 1.36x |
| 3 | 64 | 1.04M | 1.19M | 0.87x (noisy: both arms' rounds spread by ~40% and overlap) |
| 4 | 125 | 3.74M | 2.50M | 1.50x |

`sum|I|` agrees to roundoff. With LAPACK, the Cholesky path gains 15–50% of the whole function at p = 1, 2 and 4. The
2026-09-30 numbers in the original README (1.02–1.06x, factorization's 2x shrunk to 2–6% of the function) were not
recorded with their build, and are not reproduced here. And `GridFunction::ProjectGridFunction` calls Project once per element geometry, not per element,
so this is setup work. The other site, `transfer.cpp`'s LOR one, is setup work too, and it materializes the inverse,
where Cholesky also wins with LAPACK for n ≥ 27 (1.30–1.90x, [../mfem-dense-matrix](../mfem-dense-matrix)).

**Not done through Tessera.** A fact stated on a statement must still name a pointer ("'pos_mass' is not a pointer"),
and `pos_mass` is a stack DenseMatrix. Doing it through Tessera needs two things:

- Tessera must accept a fact on an object variable. The marker already receives `&var`, and the property walk would
  attach the fact to values loaded from that address.
- The DenseMatrixInverse constructor needs a `tessera_op`.
