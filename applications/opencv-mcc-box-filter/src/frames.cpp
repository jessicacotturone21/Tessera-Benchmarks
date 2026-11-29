// A loop over frames that filters every frame with one fixed kernel: the case
// where the kernel analysis can be done once instead of once per frame.
//   frames <box|rank1|general> <k> <width> <height> <frames> [reps]
// Prints the best time per frame over reps passes, and a checksum of every
// output pixel of the last pass.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

// The loop under test. Nothing in it writes K.
__attribute__((noinline)) static unsigned long long
filter_frames(const std::vector<cv::Mat> &in, cv::Mat &out, const cv::Mat &K) {
  unsigned long long sum = 0;
#ifdef LOCAL_KERNEL
  // A copy of the kernel that only this function can reach.
  const cv::Mat Kl = K.clone();
#else
#define Kl K
#endif
#ifdef PROXY_OUTSIDE
  // The kernel's InputArray proxy made once, before the loop.
  const cv::_InputArray kernel(Kl);
#else
#define kernel Kl
#endif
  const size_t n = (size_t)in[0].rows * in[0].cols;
  for (size_t f = 0; f < in.size(); ++f) {
    cv::filter2D(in[f], out, -1, kernel, cv::Point(-1, -1), 0,
                 cv::BORDER_DEFAULT);
    const unsigned char *p = out.data;
    for (size_t i = 0; i < n; ++i)
      sum = sum * 31 + p[i];
  }
  return sum;
}

int main(int argc, char **argv) {
  if (argc < 6) {
    fprintf(stderr,
            "usage: %s box|rank1|general k width height frames [reps]\n",
            argv[0]);
    return 2;
  }
  const char *kind = argv[1];
  int k = atoi(argv[2]), w = atoi(argv[3]), h = atoi(argv[4]),
      nf = atoi(argv[5]), reps = argc > 6 ? atoi(argv[6]) : 3;
  cv::Mat K;
  if (!strcmp(kind, "box")) {
    K = cv::Mat(k, k, CV_32F, cv::Scalar(1.0 / (k * k)));
  } else if (!strcmp(kind, "rank1")) {
    // Binomial weights, exact in float, so the outer product is exactly rank 1.
    cv::Mat b(k, 1, CV_32F, cv::Scalar(0));
    b.at<float>(0) = 1;
    for (int n = 1; n < k; ++n)
      for (int i = n; i > 0; --i)
        b.at<float>(i) += b.at<float>(i - 1);
    b /= (float)(1 << (k - 1));
    K = b * b.t();
  } else {
    cv::RNG rng(7);
    K = cv::Mat(k, k, CV_32F);
    rng.fill(K, cv::RNG::UNIFORM, -1.0, 1.0);
    K /= (float)(k * k);
  }
  cv::RNG rng(12345);
  std::vector<cv::Mat> in(nf);
  for (auto &m : in) {
    m.create(h, w, CV_8UC1);
    rng.fill(m, cv::RNG::UNIFORM, 0, 256);
  }
  cv::Mat out;
  double best = 1e30;
  unsigned long long sum = 0;
  for (int r = 0; r < reps; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    sum = filter_frames(in, out, K);
    double us = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0)
                    .count() /
                nf;
    if (us < best)
      best = us;
  }
  printf("%s k=%d %dx%d frames=%d: best %.3f us/frame, checksum %llu\n", kind,
         k, w, h, nf, best, sum);
  return 0;
}
