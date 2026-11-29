// OpenCV's own routines on the matrices the findings are about:
//  - Levenberg-Marquardt: solve (J^T J + lambda D) x = b, which is SPD,
//    with DECOMP_SVD (the default) vs DECOMP_CHOLESKY;
//  - EPnP: mulTransposed (M^T M, 12x12) then SVDecomp vs cv::eigen;
//  - Kalman: solve with the innovation covariance (SPD, 2-6) by SVD vs
//  Cholesky.
// Time per call (best of 5 batches) and the largest difference in results.
#include <chrono>
#include <cstdio>
#include <opencv2/core.hpp>
using namespace cv;
static double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
static Mat spd(int n, RNG &rng) {
  Mat J(2 * n, n, CV_64F);
  rng.fill(J, RNG::UNIFORM, -1, 1);
  Mat A = J.t() * J;
  A += Mat::eye(n, n, CV_64F) * 1e-3;
  return A;
}
template <class F> static double per_call(F f, int reps) {
  double best = 1e9;
  for (int b = 0; b < 5; ++b) {
    double t0 = now();
    for (int r = 0; r < reps; ++r)
      f();
    best = std::min(best, (now() - t0) / reps);
  }
  return best;
}
int main() {
  RNG rng(1);
  printf("== solve with an SPD matrix: DECOMP_SVD vs DECOMP_CHOLESKY\n");
  for (int n : {2, 4, 6, 8, 12, 50, 160, 500}) {
    Mat A = spd(n, rng), b(n, 1, CV_64F), x1, x2;
    rng.fill(b, RNG::UNIFORM, -1, 1);
    int reps = n <= 12 ? 20000 : n <= 50 ? 500 : n <= 160 ? 20 : 2;
    double ts = per_call([&] { solve(A, b, x1, DECOMP_SVD); }, reps);
    double tc = per_call([&] { solve(A, b, x2, DECOMP_CHOLESKY); }, reps);
    printf("n=%4d  SVD %10.3f us  Cholesky %9.3f us  speedup %7.1fx  rel diff "
           "%.1e\n",
           n, ts * 1e6, tc * 1e6, ts / tc, norm(x1 - x2) / norm(x1));
  }
  printf("== EPnP step: M^T M (12x12) then SVDecomp vs cv::eigen\n");
  for (int rows : {12, 60, 200}) {
    Mat M(rows, 12, CV_64F);
    rng.fill(M, RNG::UNIFORM, -1, 1);
    Mat MtM, w, u, vt, ev, evec;
    mulTransposed(M, MtM, true);
    double ts = per_call([&] { SVDecomp(MtM, w, u, vt, SVD::MODIFY_A); }, 5000);
    double te = per_call([&] { eigen(MtM, ev, evec); }, 5000);
    // EPnP uses the vectors of the smallest singular values; compare the last
    // one up to sign.
    SVDecomp(MtM, w, u, vt);
    eigen(MtM, ev, evec);
    Mat a = vt.row(11), c = evec.row(11);
    double d = std::min(norm(a - c), norm(a + c));
    printf("M %3dx12  SVDecomp %8.2f us  eigen %8.2f us  speedup %5.2fx  "
           "smallest vector diff %.1e\n",
           rows, ts * 1e6, te * 1e6, ts / te, d);
  }
  return 0;
}
