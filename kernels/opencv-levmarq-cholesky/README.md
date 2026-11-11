# OpenCV Levenberg-Marquardt: the SVD solve of an SPD system → Cholesky first

```
src/opencv_tessera.h   cv::solve is the op cv.solve(A, b, x, flags);
                       if flags == DECOMP_SVD, cv.solve(...) -> tl.solve_spd_first(...)
levmarq.cpp            LevMarqDenseLinearBackend::solveDecomposed: cv::solve(jtj, -right, x, solveMethod)
```

OpenCV's dense Levenberg-Marquardt backend (`modules/geometry/src/levmarq.cpp`, used by `solvePnP`'s iterative
method, the homography and affine refinements, stereo and multi-view calibration, and stitching bundle adjustment)
solves `(JᵀJ + λD) x = b` with `DECOMP_SVD` by default. That matrix is symmetric positive definite: JᵀJ is
positive semidefinite and the damping diagonal is clamped above zero. With geodesic acceleration on, it solves twice
per step with the same matrix, and `decompose()` is a TODO, so the SVD is done twice.

The rule sends every `cv::solve(..., DECOMP_SVD)` in `levmarq.cpp` to a helper. `flags` is a member there, so Tessera
checks it at run time. The helper tries `DECOMP_CHOLESKY` when the matrix is `CV_64F`, square and exactly symmetric
(an O(n²) check), and otherwise, or if Cholesky reports the matrix is not positive definite, does the original solve.
No fact is stated: the Cholesky attempt is the check. OpenCV's source is not edited; the header is injected with
`-include` and switched on by `-DOPENCV_TESSERA`.

| arm | how |
|---|---|
| gxx | OpenCV as `setup.sh` built it (g++) |
| rcbase | `levmarq.cpp` through reactant-clang and the Tessera passes, header off (the control) |
| tessera | the same with `-DOPENCV_TESSERA` |
| manual | `src/levmarq.manual.patch`: Cholesky first, written into `solveDecomposed` (no symmetry check) |

```
./setup.sh    # OpenCV 5.x at 370175b into OPENCV_SRC, built into OPENCV_BUILD
./build.sh    # four libopencv_geometry builds; checks that only tessera calls the helper
./run.sh      # src/lm.cpp for n = 6 ... 400 unknowns, then the solve microbenchmarks
```

## Results (2026-11-10, results/2026-11-10.txt)

`src/lm.cpp`: `cv::LevMarq` end to end on a smooth least-squares problem with n unknowns and 2n residuals, best
of 3, one core.

| unknowns | geodesic | rcbase ms | tessera ms | manual ms | speedup (rcbase ÷ tessera) |
|---|---|---|---|---|---|
| 6 | off / on | 0.078 / 0.140 | 0.064 / 0.111 | 0.064 / 0.110 | 1.2x / 1.3x |
| 20 | off / on | 0.504 / 0.988 | 0.108 / 0.193 | 0.108 / 0.184 | 4.7x / 5.1x |
| 50 | off / on | 3.88 / 7.51 | 0.306 / 0.464 | 0.295 / 0.443 | 12.7x / 16.2x |
| 160 | off / on | 119.9 / 235.7 | 7.31 / 10.08 | 7.17 / 10.01 | 16.4x / 23.4x |
| 400 | off / on | 2063 / 4010 | 121.0 / 135.6 | 116.1 / 129.0 | 17.1x / 29.6x |

- Same iterations in every arm. The solution (`sum(x)`) is the same as manual's to 12 digits, and the same as
  gxx's without geodesic acceleration; with it, the two solves' rounding differs from SVD's at about 1e-8.
- gxx and rcbase are within 3% of each other, so the speedup is the rule's.
- One solve on its own (`src/micro.cpp`): Cholesky is 3.8-9.2x faster than OpenCV's SVD at 2-6 unknowns, 16-30x at
  8-12, and 75-90x at 50-500, with the same answer to 1e-14.

## Caveats

- The helper's fallback (symmetric but not positive definite) is not exercised here: LM's matrix is always SPD.
- Only `levmarq.cpp` goes through Tessera. Other `DECOMP_SVD` solves in OpenCV on SPD matrices (the Kalman filter's,
  calibration's Schur step with `DECOMP_EIG`) would need their files compiled the same way.
- `solvePnP` (6 unknowns) shows no end-to-end change: the solve is a small part of each of its steps.
- EPnP's `mulTransposed` + `SVDecomp` → `cv::eigen` (`micro.cpp`'s second part) gives nothing in this build (0.97x).
- OpenCV is built without LAPACK, so `cv::solve` uses OpenCV's own SVD; with LAPACK the gap would be smaller.
