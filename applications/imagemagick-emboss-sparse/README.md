# SPEC 538.imagick: a mostly-zero convolution kernel → a sparse convolution

```
src/imagick_tessera.h   MorphologyApply is the op magick.morphology_apply(image, ..., method, ..., kernel, ...);
                        if method == ConvolveMorphology, -> tl.morphology_apply_maybe_sparse(...)
magick/effect.c         EmbossImage (and 22 other convolutions): MorphologyApply(image, ..., ConvolveMorphology, ...)
```

`EmbossImage` builds a (2r+1)×(2r+1) kernel and zeroes every entry off one anti-diagonal: for `-emboss 31`, 63 of
3,969 entries are non-zero. ImageMagick's convolution visits every entry for every pixel; it skips NaN entries, but
not zeros. 538.imagick is based on ImageMagick 6.8.9-1, which is the version here.

ImageMagick has no sparse convolution, so `src/imagemagick6-sparse-variant.patch` adds one to the library, the way a
library author would ship a variant with its rule: `MorphologyApplySparse` does the same convolution over the
kernel's non-zero, non-NaN entries, in the order the dense loop visits them, so every sum adds the same terms in the
same order and the result is identical. The dense loop is unchanged and stays the default. (libvips's convolution
already skips zero coefficients this way.)

The rule sends every convolution in `effect.c` to a helper that counts the kernel's zeros, one pass over the kernel
against one per pixel, and calls the sparse variant only when more than half are zero (and the kernel is a single
one, not a list); otherwise it calls `MorphologyApply` unchanged. Dense kernels are about 10% slower in the sparse
loop, which is why the choice is made per call.

| arm | how |
|---|---|
| gxx | the tree's own `effect.c` (gcc) |
| rcbase | `effect.c` through reactant-clang and the Tessera passes, header off (the control) |
| tessera | the same with `-DIMAGICK_TESSERA`: 23 call sites go to the helper |
| manual | `src/effect.manual.patch`: `EmbossImage` calls `MorphologyApplySparse` directly (gcc) |

```
./setup.sh    # ImageMagick 6 at 06e14ba2 + the variant patch, into IMAGEMAGICK6_DIR (static, no OpenMP)
./build.sh    # four `convert`s, differing only in effect.c's object
./run.sh      # emboss and two dense convolutions on a 1600x1200 image
```

## Results (2026-11-12, results/2026-11-12_051814.txt)

Pinned to CPU 64, median of 5; every output is byte for byte the same as gxx's (raw 16-bit RGBA).

| operation | gxx s | rcbase s | tessera s | manual s | speedup (rcbase ÷ tessera) |
|---|---|---|---|---|---|
| `-emboss 31` (sparse kernel) | 17.06 | 17.00 | 0.43 | 0.43 | 39.5x |
| `-edge 15` (dense) | 4.11 | 4.12 | 4.11 | 4.12 | 1.0x |
| `-blur 0x6` (separable kernel list) | 0.61 | 0.61 | 0.61 | 0.61 | 1.0x |

The 2026-11-10 run, on a loaded 24-core VM, gave 17.7x for emboss (28.78 s → 1.63 s).

## Caveats

- The speedup needs the library variant, which isn't in ImageMagick: the rule only chooses it. Most of the credit is
  the sparse loop's; what Tessera adds is choosing it at every call site where it pays, and only there.
- The whole 538.imagick run does more than emboss; how much of it is emboss depends on SPEC's input, which isn't
  public. A published GCC profile puts about half of imagick's time in convolution.
- `-morphology Convolve ...` goes through `morphology.c`, not `effect.c`, so its convolutions aren't rewritten here.
