/* c2c on real-valued complex input vs an r2c wrapper producing the SAME full
 * c2c output */
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
int main() {
  int ns[] = {1024, 16384, 262144, 4194304};
  for (int t = 0; t < 4; t++) {
    int n = ns[t];
    fftw_complex *in = fftw_malloc(sizeof(fftw_complex) * n),
                 *out = fftw_malloc(sizeof(fftw_complex) * n),
                 *out2 = fftw_malloc(sizeof(fftw_complex) * n);
    fftw_plan pc = fftw_plan_dft_1d(n, in, out, FFTW_FORWARD, FFTW_MEASURE);
    /* r2c reading the real parts of `in` in place (stride 2), writing n/2+1
     * bins into out2 */
    fftw_plan pr = fftw_plan_many_dft_r2c(1, &n, 1, (double *)in, NULL, 2, 0,
                                          out2, NULL, 1, 0, FFTW_MEASURE);
    for (int i = 0; i < n; i++) {
      in[i][0] = sin(0.1 * i) + 0.01 * (i % 7);
      in[i][1] = 0;
    }
    int reps = (int)(2e8 / (n * log2(n)));
    if (reps < 5)
      reps = 5;
    double t0 = now();
    for (int r = 0; r < reps; r++)
      fftw_execute(pc);
    double t1 = now();
    for (int r = 0; r < reps; r++) {
      fftw_execute(pr);
      for (int k = n / 2 + 1; k < n; k++) {
        out2[k][0] = out2[n - k][0];
        out2[k][1] = -out2[n - k][1];
      }
    }
    double t2 = now();
    double err = 0;
    for (int k = 0; k < n; k++)
      err = fmax(err,
                 fabs(out[k][0] - out2[k][0]) + fabs(out[k][1] - out2[k][1]));
    printf("n=%8d  c2c %.3gus  r2c+hermitian-fill %.3gus  speedup %.2fx  "
           "maxdiff %.1e\n",
           n, (t1 - t0) / reps * 1e6, (t2 - t1) / reps * 1e6,
           (t1 - t0) / (t2 - t1), err);
  }
}
