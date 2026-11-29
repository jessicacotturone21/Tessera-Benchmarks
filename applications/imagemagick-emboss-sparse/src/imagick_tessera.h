/* Tessera annotations for ImageMagick's morphology: a convolution whose
   kernel is mostly zeros runs MorphologyApplySparse, which visits only the
   non-zero entries in the same order and so gives the same result. Whether
   the kernel is mostly zeros is checked when the call runs: counting zeros is
   one pass over the kernel, next to a pass over the kernel for every pixel.
   Injected with -include; active only with -DIMAGICK_TESSERA. */
#ifndef IMAGICK_TESSERA_H
#define IMAGICK_TESSERA_H
#include "magick/MagickCore.h"
#include "magick/morphology-private.h"
#include "magick/morphology.h"
#include "magick/studio.h"

#ifdef IMAGICK_TESSERA
extern MagickExport Image *
MorphologyApply(const Image *image, const ChannelType channel,
                const MorphologyMethod method, const ssize_t iterations,
                const KernelInfo *kernel, const CompositeOperator compose,
                const double bias, ExceptionInfo *exception)
    __attribute__((
        tessera_op("magick.morphology_apply(image, channel, method, "
                   "iterations, kernel, compose, bias, exception)")));

/* The dense path calls MorphologyApply through a pointer, so the rule below
   doesn't apply to the helper's own call. */
static Image *(*volatile tl_morphology_apply_dense)(
    const Image *, const ChannelType, const MorphologyMethod, const ssize_t,
    const KernelInfo *, const CompositeOperator, const double,
    ExceptionInfo *) = MorphologyApply;

__attribute__((
    tessera_op("tl.morphology_apply_maybe_sparse(image, channel, method, "
               "iterations, kernel, compose, bias, exception)"),
    noinline)) static Image *
tl_morphology_apply_maybe_sparse(const Image *image, const ChannelType channel,
                                 const MorphologyMethod method,
                                 const ssize_t iterations,
                                 const KernelInfo *kernel,
                                 const CompositeOperator compose,
                                 const double bias, ExceptionInfo *exception) {
  size_t i, n = kernel->width * kernel->height, zeros = 0;
  for (i = 0; i < n; i++)
    if (kernel->values[i] == 0.0)
      zeros++;
  if (kernel->next == (KernelInfo *)NULL && 2 * zeros > n)
    return MorphologyApplySparse(image, channel, method, iterations, kernel,
                                 compose, bias, exception);
  return tl_morphology_apply_dense(image, channel, method, iterations, kernel,
                                   compose, bias, exception);
}

/* ConvolveMorphology is 1 in MorphologyMethod. */
#pragma optimize                                                               \
    "if method == 1, magick.morphology_apply(image, channel, method, iterations, kernel, compose, bias, exception) -> tl.morphology_apply_maybe_sparse(image, channel, method, iterations, kernel, compose, bias, exception)"
#endif
#endif
