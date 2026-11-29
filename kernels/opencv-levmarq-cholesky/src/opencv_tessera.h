// Tessera annotations for OpenCV's dense solver, injected into
// modules/geometry/src/levmarq.cpp with -include, so OpenCV's source is not
// edited. Active only with -DOPENCV_TESSERA.
//
// cv::solve with DECOMP_SVD on a symmetric positive definite matrix gives the
// same solution as a Cholesky solve, at a fraction of the cost. The rule sends
// every SVD solve to a helper that tries Cholesky when the matrix is square
// and exactly symmetric, and otherwise, or if Cholesky reports the matrix is
// not positive definite, does the original solve.
#pragma once
#include <opencv2/core.hpp>

#ifdef OPENCV_TESSERA
namespace cv {
__attribute__((tessera_op("cv.solve(A, b, x, flags)"),
               tessera_unchanged("A", "b"))) bool
solve(InputArray A, InputArray b, OutputArray x, int flags);
} // namespace cv

// The helper reaches cv::solve through a volatile pointer, so no rule
// rewrites its own calls.
static bool (*volatile tl_cv_solve)(cv::InputArray, cv::InputArray,
                                    cv::OutputArray, int) = &cv::solve;

__attribute__((tessera_op("tl.solve_spd_first(A, b, x, flags)"),
               tessera_unchanged("A", "b"), noinline)) static bool
tl_solve_spd_first(cv::InputArray A, cv::InputArray b, cv::OutputArray x,
                   int flags) {
  if (flags == cv::DECOMP_SVD && A.type() == CV_64F) {
    cv::Mat M = A.getMat();
    bool symmetric = M.rows == M.cols;
    for (int i = 0; symmetric && i < M.rows; ++i)
      for (int j = 0; j < i; ++j)
        if (M.at<double>(i, j) != M.at<double>(j, i)) {
          symmetric = false;
          break;
        }
    if (symmetric && tl_cv_solve(A, b, x, cv::DECOMP_CHOLESKY))
      return true;
  }
  return tl_cv_solve(A, b, x, flags);
}

#pragma optimize                                                               \
    "if flags == 1, cv.solve(A, b, x, flags) -> tl.solve_spd_first(A, b, x, flags)"
#endif
