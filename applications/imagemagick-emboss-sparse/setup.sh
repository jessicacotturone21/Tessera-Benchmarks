#!/usr/bin/env bash
#
# Fetches ImageMagick 6 at the commit of the 6.8.9-1 release, the version SPEC
# CPU 2017's 538.imagick is based on, into IMAGEMAGICK6_DIR, applies
# src/imagemagick6-sparse-variant.patch (adds MorphologyApplySparse, the
# library's sparse-kernel convolution; nothing else changes) and builds it as
# SPEC builds imagick: static, no OpenMP, no threads, no X, no modules.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
COMMIT=06e14ba2eaf12a5bc8330f81c2cd14bf5ccf1e7d
if [[ ! -d $IMAGEMAGICK6_DIR/.git ]]; then
  git init -q "$IMAGEMAGICK6_DIR"
  git -C "$IMAGEMAGICK6_DIR" fetch -q --depth 1 https://github.com/ImageMagick/ImageMagick6.git "$COMMIT"
  git -C "$IMAGEMAGICK6_DIR" checkout -q FETCH_HEAD
  git -C "$IMAGEMAGICK6_DIR" apply "$HERE/src/imagemagick6-sparse-variant.patch"
fi
cd "$IMAGEMAGICK6_DIR"
grep -q MorphologyApplySparse magick/morphology.c || { echo "the sparse-variant patch is not applied" >&2; exit 1; }
./configure --disable-openmp --disable-shared --enable-static --without-x --without-magick-plus-plus \
  --without-perl --without-modules --without-threads --disable-docs > configure.log 2>&1 ||
  { tail -20 configure.log >&2; exit 1; }
make -j"${JOBS:-8}" > make.log 2>&1 || { tail -20 make.log >&2; exit 1; }
echo "ImageMagick 6 $COMMIT built in $IMAGEMAGICK6_DIR"
