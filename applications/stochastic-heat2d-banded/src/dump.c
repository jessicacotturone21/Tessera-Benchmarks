/* For comparing arms at full precision (not timed): the driver is compiled
   with -Dstochastic_heat2d=stochastic_heat2d_dumped, so each solution it gets
   passes through here and is appended, as raw doubles, to $DUMP_FILE. */
#include <stdio.h>
#include <stdlib.h>

double *stochastic_heat2d(double omega[], int nx, int ny, double x[],
                          double y[], double f(double x, double y));

double *stochastic_heat2d_dumped(double omega[], int nx, int ny, double x[],
                                 double y[], double f(double x, double y)) {
  static FILE *out;
  double *u = stochastic_heat2d(omega, nx, ny, x, y, f);
  if (!out && !(out = fopen(getenv("DUMP_FILE"), "wb")))
    exit(2);
  fwrite(u, sizeof(double), (size_t)nx * ny, out);
  fflush(out);
  return u;
}
