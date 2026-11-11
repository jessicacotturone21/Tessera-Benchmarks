#!/usr/bin/env bash
#
# Fetches OpenCV 5.x at the commit the results were measured on into
# OPENCV_SRC and builds the modules the benchmark needs into OPENCV_BUILD, with
# g++ (shared libraries, no IPP/OpenCL/LAPACK/Eigen/TBB/OpenMP, so cv::solve
# uses OpenCV's own SVD and Cholesky).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
COMMIT=370175b3bd5b9a3232e583a1b21d5b4aaba822fc
if [[ ! -d $OPENCV_SRC/.git ]]; then
  git init -q "$OPENCV_SRC"
  git -C "$OPENCV_SRC" fetch -q --depth 1 https://github.com/opencv/opencv.git "$COMMIT"
  git -C "$OPENCV_SRC" checkout -q FETCH_HEAD
fi
[[ $(git -C "$OPENCV_SRC" rev-parse HEAD) == "$COMMIT" ]] || { echo "OPENCV_SRC is not at $COMMIT" >&2; exit 1; }
cmake -S "$OPENCV_SRC" -B "$OPENCV_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LIST=core,imgproc,features,flann,geometry,calib,video -DBUILD_SHARED_LIBS=ON \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF -DWITH_TBB=OFF -DWITH_OPENMP=OFF \
  > "$OPENCV_BUILD.cmake.log" 2>&1 || { tail -20 "$OPENCV_BUILD.cmake.log" >&2; exit 1; }
ninja -C "$OPENCV_BUILD" -j"${JOBS:-8}" > "$OPENCV_BUILD.ninja.log" 2>&1 || { tail -20 "$OPENCV_BUILD.ninja.log" >&2; exit 1; }
echo "OpenCV $COMMIT built in $OPENCV_BUILD"
