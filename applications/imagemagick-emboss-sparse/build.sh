#!/usr/bin/env bash
#
# Builds four `convert` programs into build/, from setup.sh's ImageMagick tree,
# which differ only in magick/effect.c (where EmbossImage and 22 other
# convolutions call MorphologyApply):
#
#   gxx      the tree's own effect.c object (gcc)
#   rcbase   effect.c through reactant-clang and the Tessera passes,
#            src/imagick_tessera.h injected but off (the control)
#   tessera  the same with -DIMAGICK_TESSERA: every convolution's
#            MorphologyApply goes to a helper that counts the kernel's zeros
#            and calls MorphologyApplySparse if more than half are zero
#   manual   effect.c with src/effect.manual.patch (EmbossImage calls
#            MorphologyApplySparse directly), gcc
#
# Each arm gets a copy of libMagickCore with its effect object; the tree is not
# modified.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
T=$IMAGEMAGICK6_DIR
require "ImageMagick 6 build (run setup.sh)" "$T/utilities/convert.o"
require "enzymexlamlir-opt" "$ENZYMEXLA_OPT"
require "mlir-translate" "$MLIR_TRANSLATE"
CORE=$T/magick/.libs/libMagickCore-6.Q16.a
WAND=$T/wand/.libs/libMagickWand-6.Q16.a
EFFECT=magick_libMagickCore_6_Q16_la-effect.o
DEPS=$(sed -n "s/^dependency_libs='\(.*\)'/\1/p" "$T/magick/libMagickCore-6.Q16.la")
FLAGS=(-DHAVE_CONFIG_H -I"$T" -I"$T/config" -I"$T/ltdl" -DMAGICKCORE_HDRI_ENABLE=0 -DMAGICKCORE_QUANTUM_DEPTH=16
       $(xml2-config --cflags 2>/dev/null || true) -O2)
mkdir -p build
link() {  # link <arm> <effect object>
  cp "$CORE" "build/libMagickCore-$1.a"
  cp "$2" "build/$EFFECT"
  (cd build && ar r "libMagickCore-$1.a" "$EFFECT")
  rm "build/$EFFECT"
  gcc -o "build/convert_$1" "$T/utilities/convert.o" "$WAND" "build/libMagickCore-$1.a" $DEPS
  echo "  built build/convert_$1"
}
(cd build && ar x "$CORE" "$EFFECT" && mv "$EFFECT" effect_gxx.o)
link gxx build/effect_gxx.o
for arm in rcbase tessera; do
  defs=(); [[ $arm == tessera ]] && defs=(-DIMAGICK_TESSERA)
  (cd "$T" && tessera_replay "$HERE/build/effect_$arm" magick/effect.c "${FLAGS[@]}" \
     -include "$HERE/src/imagick_tessera.h" "${defs[@]}" -- -O2)
  link $arm "build/effect_$arm.o"
done
cp "$T/magick/effect.c" build/effect.manual.c
(cd build && patch -s effect.manual.c < "$HERE/src/effect.manual.patch")
gcc "${FLAGS[@]}" -g -Wall -fexceptions -I"$T/magick" -c build/effect.manual.c -o build/effect_manual.o
link manual build/effect_manual.o
for arm in rcbase tessera; do
  echo "  $arm: MorphologyApply calls sent to the helper: $(grep -c 'llvm.call @tl_morphology_apply_maybe_sparse' "build/effect_$arm.final.mlir" || true)"
done
grep -q 'llvm.call @tl_morphology_apply_maybe_sparse' build/effect_tessera.final.mlir || { echo "the rule did not fire" >&2; exit 1; }
