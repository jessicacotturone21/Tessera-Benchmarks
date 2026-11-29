/* Bareiss fraction-free determinant, same inner loop as Lv-00
 * mpz_poly_resultant.c:330-337 */
#include <gmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static void det(int n, mpz_t *m, mpz_t res, int exact) {
  mpz_t *a = malloc(sizeof(mpz_t) * n * n);
  for (int i = 0; i < n * n; i++)
    mpz_init_set(a[i], m[i]);
  mpz_t pivot, temp, prev;
  mpz_inits(pivot, temp, prev, NULL);
  mpz_set_ui(prev, 1);
  for (int k = 0; k < n - 1; k++) {
    mpz_set(pivot, a[k * n + k]);
    for (int i = k + 1; i < n; i++)
      for (int j = k + 1; j < n; j++) {
        mpz_mul(temp, a[i * n + j], pivot);
        mpz_mul(a[i * n + j], a[i * n + k], a[k * n + j]);
        mpz_sub(temp, temp, a[i * n + j]);
        if (exact)
          mpz_divexact(a[i * n + j], temp, prev);
        else
          mpz_fdiv_q(a[i * n + j], temp, prev);
      }
    mpz_set(prev, pivot);
  }
  mpz_set(res, a[n * n - 1]);
  for (int i = 0; i < n * n; i++)
    mpz_clear(a[i]);
  free(a);
  mpz_clears(pivot, temp, prev, NULL);
}
int main() {
  gmp_randstate_t st;
  gmp_randinit_default(st);
  int ns[] = {50, 100, 200, 300};
  int bits[] = {64, 1024};
  for (int b = 0; b < 2; b++)
    for (int t = 0; t < 4; t++) {
      int n = ns[t];
      mpz_t *m = malloc(sizeof(mpz_t) * n * n);
      for (int i = 0; i < n * n; i++) {
        mpz_init(m[i]);
        mpz_urandomb(m[i], st, bits[b]);
        mpz_setbit(m[i], 0);
      }
      mpz_t r1, r2;
      mpz_inits(r1, r2, NULL);
      double t0 = now();
      det(n, m, r1, 0);
      double t1 = now();
      det(n, m, r2, 1);
      double t2 = now();
      printf("n=%3d entries=%4d bits  fdiv_q %.3fs  divexact %.3fs  speedup "
             "%.2fx %s\n",
             n, bits[b], t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1),
             mpz_cmp(r1, r2) ? "MISMATCH" : "");
      for (int i = 0; i < n * n; i++)
        mpz_clear(m[i]);
      free(m);
    }
}
