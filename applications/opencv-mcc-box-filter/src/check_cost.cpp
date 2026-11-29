// What the kernel check costs, per call and when its result is reused, against
// what filtering costs, to show when the check dominates.
//   check_cost      (built with g++ -DOPENCV_FILTER_TESSERA_MEMO and the
//   header)
// Part 1: ns per call of the analysis (malloc'd descriptor, freed) and of a
//         memo hit (compare against the kept copy), per kernel kind and size.
// Part 2: us per call on 8-bit images from 8x8 to 1944x1000 with a 5x5 box:
//         filter2D, boxFilter, and filter2D through the per-call and memoized
//         helpers.
#include <chrono>
#include <cstdio>
#include <vector>

template <class F> static double best_ns(F f, int iters) {
  double best = 1e30;
  for (int r = 0; r < 5; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i)
      f();
    double ns = std::chrono::duration<double, std::nano>(
                    std::chrono::steady_clock::now() - t0)
                    .count() /
                iters;
    if (ns < best)
      best = ns;
  }
  return best;
}

static cv::Mat make_kernel(int kind, int k) {
  if (kind == 0)
    return cv::Mat(k, k, CV_32F, cv::Scalar(1.0 / (k * k)));
  if (kind == 1) {
    cv::Mat b(k, 1, CV_32F, cv::Scalar(0));
    b.at<float>(0) = 1;
    for (int n = 1; n < k; ++n)
      for (int i = n; i > 0; --i)
        b.at<float>(i) += b.at<float>(i - 1);
    b /= (float)(1 << (k - 1));
    return b * b.t();
  }
  cv::Mat K(k, k, CV_32F);
  cv::RNG(7).fill(K, cv::RNG::UNIFORM, -1.0, 1.0);
  return K;
}

int main() {
  const char *names[] = {"box", "rank1", "general"};
  volatile int sink = 0;
  printf("== check cost per call (ns)\n");
  for (int k : {3, 5, 9, 15, 31})
    for (int kind = 0; kind < 3; ++kind) {
      cv::Mat K = make_kernel(kind, k);
      cv::_InputArray in(K);
      double analyze = best_ns(
          [&] {
            tl_kernel_desc *d = tl_kernel_analyze_impl(in.getMat());
            sink += d->kind;
            free(d);
          },
          20000);
      tl_kernel_desc *owned;
      tl_kernel_lookup(K, &owned);
      double memo = best_ns(
          [&] {
            tl_kernel_desc *o;
            sink += tl_kernel_lookup(in.getMat(), &o)->kind;
            free(o);
          },
          20000);
      tl_kernel_desc *d = tl_kernel_analyze_impl(K);
      printf("k=%2d %-7s kind %d  analysis %8.1f ns  memo hit %7.1f ns\n", k,
             names[kind], d->kind, analyze, memo);
      free(d);
    }
  printf("== filtering an 8-bit image with a 5x5 box (us per call)\n");
  cv::Mat K = make_kernel(0, 5);
  for (auto sz : std::vector<cv::Size>{{8, 8},
                                       {16, 16},
                                       {32, 32},
                                       {64, 64},
                                       {128, 128},
                                       {512, 512},
                                       {1944, 1000}}) {
    cv::Mat src(sz, CV_8UC1), dst;
    cv::RNG(1).fill(src, cv::RNG::UNIFORM, 0, 256);
    int it = sz.area() > 100000 ? 20 : sz.area() > 10000 ? 500 : 5000;
    cv::Point a(2, 2);
    double f2d =
        best_ns(
            [&] { cv::filter2D(src, dst, -1, K, a, 0, cv::BORDER_DEFAULT); },
            it) /
        1e3;
    double box = best_ns(
                     [&] {
                       cv::boxFilter(src, dst, -1, K.size(), a, true,
                                     cv::BORDER_DEFAULT);
                     },
                     it) /
                 1e3;
    double percall = best_ns(
                         [&] {
                           tl_kernel_desc *d = tl_kernel_analyze_impl(K);
                           tl_filter2d_with_impl(src, dst, -1, K, a, 0,
                                                 cv::BORDER_DEFAULT, d);
                           free(d);
                         },
                         it) /
                     1e3;
    double memo = best_ns(
                      [&] {
                        tl_kernel_desc *o;
                        const tl_kernel_desc *d = tl_kernel_lookup(K, &o);
                        tl_filter2d_with_impl(src, dst, -1, K, a, 0,
                                              cv::BORDER_DEFAULT, d);
                        free(o);
                      },
                      it) /
                  1e3;
    printf("%4dx%-4d filter2D %9.3f  boxFilter %9.3f  helper per-call %9.3f  "
           "helper memo %9.3f\n",
           sz.width, sz.height, f2d, box, percall, memo);
  }
  return sink == 12345;
}
