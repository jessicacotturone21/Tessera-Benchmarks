// Tessera annotations for cv::filter2D, injected with -include, so OpenCV's
// source is not edited. A 2D kernel that is a normalized box (every entry
// exactly 1/area) runs as cv::boxFilter, and one that is exactly rank 1 (every
// row an exact multiple of one row) as cv::sepFilter2D, with the same anchor,
// delta, border and output depth; any other kernel runs filter2D as before.
//
//   -DOPENCV_FILTER_TESSERA        one helper looks at the kernel at every call
//   -DOPENCV_FILTER_TESSERA_SPLIT  the rule splits the call: a pure op analyzes
//                                  the kernel (kind, plus row and column
//                                  vectors for rank 1) into new memory, a
//                                  second op filters with that analysis, then
//                                  it is freed. tessera-hoist-invariant can
//                                  move the analysis out of a loop that leaves
//                                  the kernel alone.
//   -DOPENCV_FILTER_TESSERA_MEMO   as OPENCV_FILTER_TESSERA, but the helper
//                                  keeps the analyses of the last few kernels,
//                                  each with a copy of the kernel's entries,
//                                  and reuses one only if the kernel's type,
//                                  size and every byte still match that copy.
#pragma once
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <stdlib.h>

#if defined(OPENCV_FILTER_TESSERA_MEMO) && !defined(OPENCV_FILTER_TESSERA)
#define OPENCV_FILTER_TESSERA
#endif

#if defined(OPENCV_FILTER_TESSERA) || defined(OPENCV_FILTER_TESSERA_SPLIT)
namespace cv {
__attribute__((
    tessera_op(
        "cv.filter2D(src, dst, ddepth, kernel, anchor, delta, borderType)"),
    tessera_unchanged("src", "kernel"))) void
filter2D(InputArray src, OutputArray dst, int ddepth, InputArray kernel,
         Point anchor, double delta, int borderType);
} // namespace cv

// The original, through a pointer, so no rule rewrites the helpers' own calls.
static void (*volatile tl_cv_filter2D)(cv::InputArray, cv::OutputArray, int,
                                       cv::InputArray, cv::Point, double,
                                       int) = &cv::filter2D;

enum { TL_KERNEL_GENERAL = 0, TL_KERNEL_BOX = 1, TL_KERNEL_RANK1 = 2 };

// The analysis of one kernel, in one malloc'd block so free() releases it:
// kind, and for rank 1 the row vector kx (cols entries) then the column
// scales ky (rows entries), with K(i,j) == ky[i] * kx[j] exactly.
struct tl_kernel_desc {
  int kind, rows, cols;
  double v[];
};

static tl_kernel_desc *tl_kernel_analyze_impl(const cv::Mat &K) {
  int rows = K.rows, cols = K.cols;
  tl_kernel_desc *d = (tl_kernel_desc *)malloc(sizeof(tl_kernel_desc) +
                                               sizeof(double) * (rows + cols));
  d->kind = TL_KERNEL_GENERAL;
  d->rows = rows;
  d->cols = cols;
  if (K.empty() || K.channels() != 1 ||
      (K.depth() != CV_32F && K.depth() != CV_64F) || rows == 1 || cols == 1)
    return d;
  bool f32 = K.depth() == CV_32F;
  auto at = [&](int i, int j) {
    return f32 ? (double)K.at<float>(i, j) : K.at<double>(i, j);
  };
  // A normalized box: every entry is 1/area as filter2D sees it (rounded to
  // float for a float kernel).
  double box = 1.0 / ((double)rows * cols),
         expect = f32 ? (double)(float)box : box;
  bool isbox = true;
  for (int i = 0; isbox && i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      if (at(i, j) != expect) {
        isbox = false;
        break;
      }
  if (isbox) {
    d->kind = TL_KERNEL_BOX;
    return d;
  }
  // Rank 1: pivot on the first non-zero entry K(r0,c0); kx = row r0,
  // ky[i] = K(i,c0) / K(r0,c0), and every entry must equal ky[i] * kx[j]
  // exactly.
  int r0 = -1, c0 = -1;
  for (int i = 0; r0 < 0 && i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      if (at(i, j) != 0.0) {
        r0 = i;
        c0 = j;
        break;
      }
  if (r0 < 0)
    return d;
  double *kx = d->v, *ky = d->v + cols;
  for (int j = 0; j < cols; ++j)
    kx[j] = at(r0, j);
  for (int i = 0; i < rows; ++i)
    ky[i] = at(i, c0) / at(r0, c0);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j)
      if (at(i, j) != ky[i] * kx[j])
        return d;
  d->kind = TL_KERNEL_RANK1;
  return d;
}

// filter2D for a kernel whose analysis is d.
static void tl_filter2d_with_impl(cv::InputArray src, cv::OutputArray dst,
                                  int ddepth, cv::InputArray kernel,
                                  cv::Point anchor, double delta,
                                  int borderType, const tl_kernel_desc *d) {
  if (d && d->kind == TL_KERNEL_BOX && delta == 0) {
    cv::boxFilter(src, dst, ddepth, cv::Size(d->cols, d->rows), anchor, true,
                  borderType);
    return;
  }
  if (d && d->kind == TL_KERNEL_RANK1) {
    cv::Mat kx(1, d->cols, CV_64F, (void *)d->v),
        ky(d->rows, 1, CV_64F, (void *)(d->v + d->cols));
    cv::sepFilter2D(src, dst, ddepth, kx, ky, anchor, delta, borderType);
    return;
  }
  tl_cv_filter2D(src, dst, ddepth, kernel, anchor, delta, borderType);
}
#endif

#ifdef OPENCV_FILTER_TESSERA_MEMO
#include <string.h>
// The analyses of the last kernels this thread filtered with. An entry is
// reused only when the kernel has the same type and size and the same bytes
// as the copy kept with it, so a kernel changed in place is analyzed again:
// the reuse check reads the whole kernel, as the analysis does, but does
// nothing else.
struct tl_kernel_memo {
  int type = -1, rows = 0, cols = 0;
  size_t bytes = 0;
  unsigned char *copy = nullptr;
  tl_kernel_desc *desc = nullptr;
};
static thread_local tl_kernel_memo tl_memo[4];
static thread_local unsigned tl_memo_next;

static const tl_kernel_desc *tl_kernel_lookup(const cv::Mat &K,
                                              tl_kernel_desc **owned) {
  *owned = nullptr;
  size_t bytes = K.total() * K.elemSize();
  if (!K.isContinuous() || bytes > 65536)
    return *owned = tl_kernel_analyze_impl(K);
  for (tl_kernel_memo &m : tl_memo)
    if (m.desc && m.type == K.type() && m.rows == K.rows && m.cols == K.cols &&
        !memcmp(m.copy, K.data, bytes))
      return m.desc;
  tl_kernel_memo &m = tl_memo[tl_memo_next++ % 4];
  free(m.desc);
  free(m.copy);
  m.type = K.type();
  m.rows = K.rows;
  m.cols = K.cols;
  m.bytes = bytes;
  m.copy = (unsigned char *)malloc(bytes);
  memcpy(m.copy, K.data, bytes);
  m.desc = tl_kernel_analyze_impl(K);
  return m.desc;
}
#endif

#ifdef OPENCV_FILTER_TESSERA
__attribute__((tessera_op("tl.filter2d_structured(src, dst, ddepth, kernel, "
                          "anchor, delta, borderType)"),
               tessera_unchanged("src", "kernel"), noinline)) static void
tl_filter2d_structured(cv::InputArray src, cv::OutputArray dst, int ddepth,
                       cv::InputArray kernel, cv::Point anchor, double delta,
                       int borderType) {
#ifdef OPENCV_FILTER_TESSERA_MEMO
  tl_kernel_desc *owned;
  const tl_kernel_desc *d = tl_kernel_lookup(kernel.getMat(), &owned);
  tl_filter2d_with_impl(src, dst, ddepth, kernel, anchor, delta, borderType, d);
  free(owned);
#else
  tl_kernel_desc *d = tl_kernel_analyze_impl(kernel.getMat());
  tl_filter2d_with_impl(src, dst, ddepth, kernel, anchor, delta, borderType, d);
  free(d);
#endif
}
#pragma optimize                                                               \
    "cv.filter2D(src, dst, ddepth, kernel, anchor, delta, borderType) -> tl.filter2d_structured(src, dst, ddepth, kernel, anchor, delta, borderType)"
#endif

#ifdef OPENCV_FILTER_TESSERA_SPLIT
extern "C" __attribute__((tessera_op("c.free(p)"))) void free(void *p) noexcept;

__attribute__((pure_tessera_op("tl.kernel_analyze(kernel)"),
               noinline)) static tl_kernel_desc *
tl_kernel_analyze(cv::InputArray kernel) {
  return tl_kernel_analyze_impl(kernel.getMat());
}
__attribute__((tessera_op("tl.filter2d_with(src, dst, ddepth, kernel, anchor, "
                          "delta, borderType, d)"),
               tessera_unchanged("src", "kernel", "d"), noinline)) static void
tl_filter2d_with(cv::InputArray src, cv::OutputArray dst, int ddepth,
                 cv::InputArray kernel, cv::Point anchor, double delta,
                 int borderType, tl_kernel_desc *d) {
  tl_filter2d_with_impl(src, dst, ddepth, kernel, anchor, delta, borderType, d);
}
#pragma optimize                                                               \
    "cv.filter2D(src, dst, ddepth, kernel, anchor, delta, borderType) -> d = tl.kernel_analyze(kernel); tl.filter2d_with(src, dst, ddepth, kernel, anchor, delta, borderType, d); c.free(d)"
#endif
