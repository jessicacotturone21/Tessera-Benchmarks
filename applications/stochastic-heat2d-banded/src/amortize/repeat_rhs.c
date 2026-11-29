/* Derived microbenchmark (not part of Burkardt's program): the amortized
   check. stochastic_heat2d's driver rebuilds the matrix before every solve, so
   its band check cannot be reused. Here the same matrix (the program's own
   five-point matrix, assembled by its interior(), with Dirichlet rows on the
   boundary) is solved for many right-hand sides in one loop that does not
   change it, which is where tessera-hoist-invariant can move the pure
   tl.bandwidth check out of the loop.

     repeat_rhs <nx> <solves>    n = nx * nx unknowns

   With -DCHANGE_A the loop also writes an entry outside the band before each
   solve (the control): the check must then stay in the loop. With
   -DMANUAL it calls dgbsv with the known bandwidth (src/manual_band.c). */
#include "stochastic_heat2d.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void r8mat_fs_band(int n, int kl, int ku, double a[], double x[]);

static double source(double x, double y) { return 1.0 + x * y; }

/* Dirichlet rows on the boundary: u = 1 on the right edge, 0 elsewhere.
   stochastic_heat2d.c calls a boundary() that its driver defines; this is ours.
 */
void boundary(int nx, int ny, double x[], double y[], int n, double a[],
              double rhs[]) {
  for (int i = 0; i < ny; ++i)
    for (int j = 0; j < nx; ++j)
      if (i == 0 || j == 0 || i == ny - 1 || j == nx - 1) {
        int k = i * nx + j;
        a[k + (size_t)k * n] = 1.0;
        rhs[k] = j == nx - 1 ? 1.0 : 0.0;
      }
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
  int nx = argc > 1 ? atoi(argv[1]) : 21,
      solves = argc > 2 ? atoi(argv[2]) : 441;
  int n = nx * nx;
  /* Without this, the pipeline versions the loop body on n > 0 and the calls
     end up inside an if, where tessera-hoist-invariant doesn't look. */
  if (nx < 3 || solves < 1)
    return 1;
  double omega[4] = {1.0, -2.0, 4.0, 0.0};
  double *xs = r8vec_linspace_new(nx, 0.0, 1.0);
  double *a = calloc((size_t)n * n, sizeof(double));
  double *rhs = malloc(sizeof(double) * n), *u = malloc(sizeof(double) * n);
  interior(omega, nx, nx, xs, xs, source, n, a, rhs);
  boundary(nx, nx, xs, xs, n, a, rhs);
  double sum = 0.0, t = now();
  for (int r = 0; r < solves; ++r) {
#ifdef CHANGE_A
    /* The top-right corner, far outside the band: from the first solve on the
       matrix is not banded, so every solve must take the dense path. A check
       wrongly hoisted above this loop would see the banded matrix and drop the
       entry, and the checksum would differ from rcbase_change's. */
    a[(size_t)(n - 1) * n] += 1e-3;
#endif
    for (int i = 0; i < n; ++i)
      u[i] = rhs[i] * (1.0 + 1e-3 * r);
#ifdef MANUAL
    r8mat_fs_band(n, nx, nx, a, u);
#else
    r8mat_fs(n, a, u);
#endif
    for (int i = 0; i < n; ++i)
      sum += u[i];
  }
  t = now() - t;
  printf("nx %d n %d solves %d time %.6f s per-solve %.1f us checksum %.17g\n",
         nx, n, solves, t, t / solves * 1e6, sum);
  return 0;
}
