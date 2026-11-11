#!/usr/bin/env bash
#
# Fetches OpenCV 5.x at the commit the results were measured on into
# OPENCV_SRC and builds it into OPENCV_BUILD with g++, as
# kernels/opencv-levmarq-cholesky/setup.sh does, plus the objdetect module
# (skipped if OPENCV_BUILD already has libopencv_objdetect). Then fetches the
# MCC test image from opencv_extra at a pinned commit and stores it as raw BGR
# in data/ (this OpenCV has no imgcodecs; Python's PIL decodes the JPEG).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
COMMIT=370175b3bd5b9a3232e583a1b21d5b4aaba822fc
EXTRA_COMMIT=3e0fb1fcfff38155c63d4759940d3e07943752bc
if [[ ! -d $OPENCV_SRC/.git ]]; then
  git init -q "$OPENCV_SRC"
  git -C "$OPENCV_SRC" fetch -q --depth 1 https://github.com/opencv/opencv.git "$COMMIT"
  git -C "$OPENCV_SRC" checkout -q FETCH_HEAD
fi
[[ $(git -C "$OPENCV_SRC" rev-parse HEAD) == "$COMMIT" ]] || { echo "OPENCV_SRC is not at $COMMIT" >&2; exit 1; }
if ! ls "$OPENCV_BUILD"/lib/libopencv_objdetect.so.* > /dev/null 2>&1; then
  cmake -S "$OPENCV_SRC" -B "$OPENCV_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_LIST=core,imgproc,features,flann,geometry,calib,video,objdetect -DBUILD_SHARED_LIBS=ON \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
    -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF -DWITH_TBB=OFF -DWITH_OPENMP=OFF \
    > "$OPENCV_BUILD.cmake.log" 2>&1 || { tail -20 "$OPENCV_BUILD.cmake.log" >&2; exit 1; }
  ninja -C "$OPENCV_BUILD" -j"${JOBS:-8}" > "$OPENCV_BUILD.ninja.log" 2>&1 || { tail -20 "$OPENCV_BUILD.ninja.log" >&2; exit 1; }
fi
mkdir -p "$HERE/data"
if [[ ! -f $HERE/data/mcc_ccm_test.bgr ]]; then
  X=$(mktemp -d)
  git init -q "$X/opencv_extra"
  git -C "$X/opencv_extra" fetch -q --depth 1 --filter=blob:none https://github.com/opencv/opencv_extra.git "$EXTRA_COMMIT"
  git -C "$X/opencv_extra" sparse-checkout set testdata/cv/mcc > /dev/null
  git -C "$X/opencv_extra" checkout -q FETCH_HEAD
  python3 - "$X/opencv_extra/testdata/cv/mcc/mcc_ccm_test.jpg" "$HERE/data/mcc_ccm_test.bgr" <<'PY'
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGB')
assert im.size == (900, 463), im.size
r, g, b = im.split()
open(sys.argv[2], 'wb').write(Image.merge('RGB', (b, g, r)).tobytes())
PY
  rm -rf "$X"
fi
echo "OpenCV $COMMIT in $OPENCV_BUILD; test image in data/mcc_ccm_test.bgr (900x463 BGR)"
