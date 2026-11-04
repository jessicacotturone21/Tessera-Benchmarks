/* Single-core bandwidth probe for the roofline ceilings.
 * Kernels: read-only sum (like a dot product / SpMV stream) and triad (a = b + s*c).
 * Bytes counted: sum 8/elt, triad 24/elt (write-allocate not counted, as in STREAM).
 * Usage: bw <bytes_per_array> <min_seconds> */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(int argc, char **argv) {
  size_t bytes = strtoull(argv[1], 0, 10), n = bytes / 8;
  double minsec = atof(argv[2]);
  double *a = aligned_alloc(64, n * 8), *b = aligned_alloc(64, n * 8), *c = aligned_alloc(64, n * 8);
  for (size_t i = 0; i < n; i++) { a[i] = 0; b[i] = 1.0 + i * 1e-9; c[i] = 2.0; }
  double best_sum = 0, best_triad = 0, sink = 0;
  for (int pass = 0; pass < 2; pass++) {
    for (int rep = 0; rep < 5; rep++) {
      long iters = 0; double t0 = now(), t;
      do { double s = 0;
#pragma GCC ivdep
        for (size_t i = 0; i < n; i++) s += b[i];
        sink += s; b[iters % n] += s * 1e-300; iters++; t = now() - t0; } while (t < minsec / 10);
      double bw = iters * 8.0 * n / t; if (bw > best_sum) best_sum = bw;
      iters = 0; t0 = now();
      do {
        for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
        iters++; t = now() - t0; } while (t < minsec / 10);
      bw = iters * 24.0 * n / t; if (bw > best_triad) best_triad = bw;
      sink += a[n / 2];
    }
  }
  printf("%zu %.2f %.2f %g\n", bytes, best_sum / 1e9, best_triad / 1e9, sink * 0);
  return 0;
}
