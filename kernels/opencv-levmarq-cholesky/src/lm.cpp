// OpenCV's Levenberg-Marquardt optimizer end to end, on a smooth
// least-squares problem with n unknowns and 2n residuals:
//   r = A x + 0.1 sin(x[i mod n]) - b,
// with and without geodesic acceleration. Time per optimize() (best of 3)
// and a checksum of the result, to compare base and patched OpenCV.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <opencv2/core.hpp>
#include <opencv2/geometry.hpp>
using namespace cv;
static double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
int main(int argc, char **argv) {
  int n = atoi(argv[1]), m = 2 * n;
  bool geo = argc > 2 && atoi(argv[2]);
  RNG rng(5);
  Mat A(m, n, CV_64F), b(m, 1, CV_64F);
  rng.fill(A, RNG::UNIFORM, -1, 1);
  rng.fill(b, RNG::UNIFORM, -1, 1);
  auto cb = [&](InputOutputArray p, OutputArray err, OutputArray J) -> bool {
    Mat x = p.getMat();
    Mat r = A * x - b;
    for (int i = 0; i < m; ++i)
      r.at<double>(i) += 0.1 * std::sin(x.at<double>(i % n));
    err.assign(r);
    if (J.needed()) {
      Mat Jm = A.clone();
      for (int i = 0; i < m; ++i)
        Jm.at<double>(i, i % n) += 0.1 * std::cos(x.at<double>(i % n));
      J.assign(Jm);
    }
    return true;
  };
  double best = 1e9, sum = 0;
  int iters = 0;
  for (int r = 0; r < 3; ++r) {
    Mat x = Mat::zeros(n, 1, CV_64F);
    LevMarq solver(x, cb,
                   LevMarq::Settings().setMaxIterations(50).setGeodesic(geo));
    double t0 = now();
    LevMarq::Report rep = solver.optimize();
    double t = now() - t0;
    best = std::min(best, t);
    sum = cv::sum(x)[0];
    iters = rep.iters;
  }
  printf("n=%4d geodesic=%d  %10.3f ms  iterations %d  sum(x) %.12f\n", n, geo,
         best * 1e3, iters, sum);
}
