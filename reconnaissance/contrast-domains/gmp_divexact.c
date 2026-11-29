#include <gmp.h>
#include <stdio.h>
#include <time.h>
static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
int main() {
  gmp_randstate_t st;
  gmp_randinit_default(st);
  mpz_t a, d, n, q;
  mpz_inits(a, d, n, q, NULL);
  int sizes[][2] = {{128, 64},     {1024, 512},    {4096, 2048},
                    {16384, 8192}, {65536, 32768}, {262144, 131072},
                    {4096, 64},    {65536, 64},    {65536, 1024}};
  for (unsigned k = 0; k < sizeof sizes / sizeof sizes[0]; k++) {
    int qb = sizes[k][0] - sizes[k][1], db = sizes[k][1];
    mpz_urandomb(q, st, qb);
    mpz_urandomb(d, st, db);
    mpz_setbit(d, db - 1);
    mpz_setbit(d, 0);
    mpz_mul(n, q, d); /* n is an exact multiple of d */
    long reps = 2e8 / (sizes[k][0] * 1.0);
    if (reps < 20)
      reps = 20;
    if (reps > 2000000)
      reps = 2000000;
    double t0 = now();
    for (long r = 0; r < reps; r++)
      mpz_tdiv_q(a, n, d);
    double t1 = now();
    for (long r = 0; r < reps; r++)
      mpz_divexact(a, n, d);
    double t2 = now();
    printf("n=%7d bits d=%7d bits  tdiv_q %.3gus  divexact %.3gus  speedup "
           "%.2fx\n",
           sizes[k][0], db, (t1 - t0) / reps * 1e6, (t2 - t1) / reps * 1e6,
           (t1 - t0) / (t2 - t1));
  }
  /* single-limb divisor: tdiv_q_ui vs divexact_ui (binomial-coefficient style)
   */
  mpz_urandomb(n, st, 4096);
  unsigned long dd = 1000003UL;
  mpz_mul_ui(n, n, dd);
  long reps = 2000000;
  double t0 = now();
  for (long r = 0; r < reps; r++)
    mpz_tdiv_q_ui(a, n, dd);
  double t1 = now();
  for (long r = 0; r < reps; r++)
    mpz_divexact_ui(a, n, dd);
  double t2 = now();
  printf(
      "4096-bit / ulong: tdiv_q_ui %.3gus divexact_ui %.3gus speedup %.2fx\n",
      (t1 - t0) / reps * 1e6, (t2 - t1) / reps * 1e6, (t1 - t0) / (t2 - t1));
}
