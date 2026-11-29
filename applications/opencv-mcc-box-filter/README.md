# OpenCV color-checker detector: a box kernel in filter2D → boxFilter

```
src/opencv_filter_tessera.h   cv::filter2D is the op cv.filter2D(src, dst, ddepth, kernel, anchor, delta, borderType);
                              cv.filter2D(...) -> tl.filter2d_structured(...)
wiener_filter.cpp             CWienerFilter::wiener2: two filter2D calls with a 5x5 kernel of 1/25
```

OpenCV's Macbeth color-checker detector (`cv::mcc::CCheckerDetector`, `modules/objdetect/src/mcc/`) resizes the image
so its short side is 1000 pixels, converts it to gray, and runs a 5×5 Wiener filter on it
(`checker_detector.cpp:544`). The Wiener filter (`wiener_filter.cpp:62-70`) builds the kernel
`Mat(5, 5, CV_32F, Scalar(1.0/25))` and calls `cv::filter2D` twice with it, for the local mean and the local mean of
squares. A kernel whose entries are all 1/area is a normalized box filter, and `cv::boxFilter` computes it with a
running sum, independent of the kernel size; `filter2D` does 25 multiply-adds per pixel. At 5×5 (area 25) filter2D
does not switch to its DFT path (it does from area 50, or 130 for 8-bit images), and the DFT path does not remove the
gap at larger kernels either (15×15 on 1944×1000: filter2D 29 ms, boxFilter 2.1 ms).

The rule sends every `cv::filter2D` in `wiener_filter.cpp` to a helper. The kernel is a run-time value, so the helper
looks at it: a single-channel float kernel whose entries all equal 1/area exactly (rounded to the kernel's type),
with `delta == 0`, goes to `boxFilter(normalize=true)`; one that is exactly rank 1 (every entry equals
`ky[i] * kx[j]` exactly, with `kx` a row of the kernel and `ky` the ratios down a column) goes to `sepFilter2D(kx, ky)`;
any other kernel goes to the original `filter2D`, through a volatile pointer. Anchor, border, delta and output
depth are passed through unchanged. OpenCV's source is not edited: the header is injected with `-include` and
switched on by a `-D` define.

| arm | how |
|---|---|
| gxx | OpenCV as `setup.sh` built it (g++) |
| rcbase | `wiener_filter.cpp` through reactant-clang and the Tessera passes, header off (the control) |
| tessera | the same with `-DOPENCV_FILTER_TESSERA`: the helper analyzes the kernel on every call |
| memo | the same with `-DOPENCV_FILTER_TESSERA_MEMO`: the helper reuses the analysis of a kernel it has seen |
| split | (frames loop only) `-DOPENCV_FILTER_TESSERA_SPLIT` plus `tessera-hoist-invariant`: the rule splits the call into a pure analysis op and a filter op, so the analysis could leave a loop |
| manual | `src/wiener_filter.manual.patch`: `boxFilter` written into `wiener2` (no check) |

```
./setup.sh    # OpenCV 5.x at 370175b (with objdetect), and the MCC test image from opencv_extra 3e0fb1f as raw BGR
./build.sh    # five libopencv_objdetect builds, the frames loop, the check-cost benchmark; checks the rule fired
./run.sh      # MCC end to end, the frames loop, the check cost; writes results/<date>.txt
```

`setup.sh` decodes the JPEG with Python's PIL (this OpenCV has no imgcodecs); use a `python3` that has it.

## Results (2026-11-12, results/2026-11-12_141400.txt, pinned to CPU 64, median of 5)

**MCC detector end to end** (`src/mcc_bench.cpp`, OpenCV's perf-test setup: `process(img, 1)` with MCC24 on
`cv/mcc/mcc_ccm_test.jpg`, best of 10 calls per run). Every arm finds the same chart, same corners and same mean chart
color.

| gxx ms | rcbase ms | tessera ms | memo ms | manual ms | speedup (rcbase ÷ tessera) |
|---|---|---|---|---|---|
| 56.4 | 56.7 | 53.0 | 53.0 | 53.2 | 1.07x |

The rewrite saves about 3.7 ms of a 57 ms detection; the rest (contour search, chart fitting) is unchanged. Tessera
matches the hand edit. (The 2026-11-10 run, on a loaded 24-core VM, gave the same 1.07x at 152.8 → 142.5 ms.)

**A loop over frames with one 5×5 kernel** (`src/frames.cpp`, µs per frame, best of 3 passes per run, including a
byte-by-byte checksum of every output; checksums equal in every arm)

| kernel | frames | rcbase | tessera | memo | split | rcbase ÷ tessera |
|---|---|---|---|---|---|---|
| box | 2000 × 64×64 | 8.72 | 4.35 | 4.81 | 4.33 | 2.0x |
| box | 20 × 1944×1000 | 3264 | 1507 | 1548 | 1496 | 2.2x |
| rank 1 (binomial) | 2000 × 64×64 | 8.70 | 5.99 | 5.92 | 5.97 | 1.5x |
| rank 1 (binomial) | 20 × 1944×1000 | 3325 | 1895 | 1853 | 1876 | 1.8x |
| general (random) | 2000 × 64×64 | 8.77 | 8.82 | 8.77 | 8.83 | 0.99x |
| general (random) | 20 × 1944×1000 | 3319 | 3334 | 3312 | 3320 | 1.00x |

**The check's own cost** (`src/check_cost.cpp`, ns per call): the analysis (one pass for the box test, two for rank
1, plus a malloc'd descriptor) against a memo hit (type/size compare plus `memcmp` against the kept copy).

| kernel | 3×3 | 5×5 | 9×9 | 15×15 | 31×31 |
|---|---|---|---|---|---|
| box: analysis / memo hit | 31 / 27 | 36 / 26 | 65 / 28 | 137 / 33 | 508 / 54 |
| rank 1: analysis / memo hit | 50 / 29 | 83 / 26 | 161 / 29 | 371 / 31 | 186 / 58 (not exact in float, so general) |
| general: analysis / memo hit | 40 / 28 | 51 / 28 | 70 / 28 | 100 / 32 | 176 / 53 |

5×5 box on 8-bit images, µs per call: 8×8 filter2D 1.39, boxFilter 0.52, helper 0.54; 64×64 6.34 / 2.36 / 2.34;
1944×1000 2084 / 262 / 263.

**When the check dominates.** It costs 0.03–0.5 µs and is O(k²); filtering is O(pixels × k²) (filter2D) or O(pixels)
(boxFilter). Even on an 8×8 image the 5×5 box gain (0.85 µs) is more than 20 times the check (0.04 µs). Where there
is no gain (a general kernel) the check is pure overhead: 0.05 µs on a 1.4 µs call at 8×8 (4%), unmeasurable from
64×64 up. The
check would dominate only on images of a few pixels, or with kernels much larger than the image.

**Amortizing the check.**
- *Hoisting does not fire here.* With `tessera-hoist-invariant` in the pipeline, the analysis op stays in the frame
  loop (`results/2026-11-10.rewrites.txt`), also when the kernel's `InputArray` is made before the loop and the kernel
  is a local copy (both tried by hand with `-DPROXY_OUTSIDE -DLOCAL_KERNEL`; `build.sh` builds only the plain loop).
  The handle the op reads is the `InputArray` proxy, a stack struct the inlined constructor writes with stores.
  Property propagation tracks only a pointer that is passed to calls or loaded through (`isOnlyPassedToCalls`), so
  most likely it can't show the kernel unchanged and the pass leaves the call (read from the source; not traced). Any OpenCV API taking
  `InputArray` hits this; it needs Tessera to see through the proxy, not a different header.
- *Memoizing is sound but saves little.* The `memo` helper keeps the last four kernels (per thread) with a copy of
  their bytes, and reuses an analysis only if type, size and every byte match. A cheaper key (data pointer, size) would
  be unsound: OpenCV kernels are changed in place (`K.at<float>(i,j) = ...`) without the pointer changing. So the
  reuse check also reads the whole kernel; it is 1.1–9 times cheaper than the analysis, but both are far below the
  filter's cost, and end to end memo and per-call are within noise.
- *A profile across runs* (record which call sites saw a box or rank-1 kernel, then build a guarded fast path) was not
  built: the per-call check already costs under 0.2% of the filter at the MCC's size.

## Caveats

- The gain end to end is modest (1.07x): the box filters are a small part of the detector. The frames loop and the
  microbenchmarks show the per-call gain (2–9x per filter call) when filtering is the main work.
- The rank-1 test is exact. A Gaussian built in float as an outer product (`g * g.t()`) usually rounds to a kernel that
  is not exactly rank 1, and goes to filter2D; so does the 31×31 binomial kernel above. A tolerance would change
  output bits.
- boxFilter and sepFilter2D gave bit-identical 8-bit output to filter2D in every case measured here (5×5 box and
  binomial kernels, 3–15 box kernels on random images). OpenCV doesn't promise that; for float images the summation
  order differs and results can differ in the last bits.
- The memo cache is never freed at thread exit (four small entries per thread).
- OpenCV is built with its pthreads backend; `taskset` keeps every arm on one core.
- Toolchain: the one in the results file's header (Enzyme-JaX `21add01a1390`, Reactant `25e6791c0ffc`), with
  `tessera-hoist-invariant` added to the pipeline for the `split` arm.
