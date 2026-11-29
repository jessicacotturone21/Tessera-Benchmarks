// OpenCV's Macbeth color-checker detector (objdetect/mcc) on OpenCV's own test
// image, the way its perf test runs it (modules/objdetect/perf/perf_mcc.cpp):
// CCheckerDetector::process with MCC24. The image is read as raw BGR (OpenCV
// here is built without imgcodecs). Prints the best time per process() call,
// and what was found (box corners and the mean of the chart colors), so arms
// can be compared.
//   mcc_bench <image.bgr> <width> <height> [reps]
#include <chrono>
#include <cstdio>
#include <fstream>
#include <opencv2/core.hpp>
#include <opencv2/objdetect/mcc_checker_detector.hpp>
#include <vector>
using namespace cv;
static double now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
int main(int argc, char **argv) {
  int w = atoi(argv[2]), h = atoi(argv[3]),
      reps = argc > 4 ? atoi(argv[4]) : 20;
  std::vector<char> buf((size_t)w * h * 3);
  std::ifstream(argv[1], std::ios::binary).read(buf.data(), buf.size());
  Mat img(h, w, CV_8UC3, buf.data());
  Ptr<mcc::CCheckerDetector> detector = mcc::CCheckerDetector::create();
  detector->setColorChartType(mcc::MCC24);
  double best = 1e9;
  bool found = false;
  for (int r = 0; r < reps; ++r) {
    double t0 = now();
    found = detector->process(img, 1);
    best = std::min(best, now() - t0);
  }
  printf("process: best %.3f ms over %d calls, found %d", best * 1e3, reps,
         found);
  if (found) {
    Ptr<mcc::CChecker> c = detector->getBestColorChecker();
    std::vector<Point2f> box = c->getBox();
    printf("  box");
    for (auto &p : box)
      printf(" (%.3f,%.3f)", p.x, p.y);
    Mat rgb = c->getChartsRGB(false);
    printf("  charts mean %.6f", mean(rgb)[0]);
  }
  printf("\n");
  return 0;
}
