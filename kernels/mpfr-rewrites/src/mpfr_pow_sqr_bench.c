#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>
#include "tessera_mpfr_rules.h"

/*
 * This benchmark tests the optimization:
 *   mpfr_pow_ui(z, x, 2) -> mpfr_sqr(z, x)
 *
 * Compare runtime with tessera annotations enabled and pragma included
 * to the baseline runtime without tessera annotations.
 *
 * Swept across precisions because the payoff shrinks as precision grows.
 * Measured ceilings for the rewrite itself, gcc -O0, same libmpfr.a:
 *
 *   prec     pow_ui(x,2)    sqr    speedup
 *     53             5.5    4.0      1.39x
 *    512            32.8   31.1      1.05x
 *   4096           660.8  660.2      1.00x
 *
 * What is being removed is mpfr_pow_ui's dispatch -- its binary-exponentiation
 * setup and the temporary it works in -- not any mantissa arithmetic, since
 * for exponent 2 it ends up doing one squaring either way. That overhead is
 * roughly constant, so it dominates at 53 bits and disappears into the noise
 * once the actual multiply costs hundreds of nanoseconds.
 */

static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

static void run(mpfr_prec_t prec, int iterations) {
  mpfr_t x, z;
  mpfr_init2(x, prec);
  mpfr_init2(z, prec);

  // A full-mantissa irrational rather than a small integer, so every
  // iteration does the rounding work that dominates a realistic call instead
  // of taking MPFR's exact-result path.
  mpfr_const_pi(x, MPFR_RNDN);

  // Force clang to emit mpfr_sqr's declaration (and its tessera_op
  // annotation) even though it's never really called here: the rewrite needs
  // mpfr.sqr's tessera.define present in the module to retarget to. See the
  // comment in mpfr_mul_sqr_bench.c for why this must be a dead *call* behind
  // a *volatile* guard rather than an address-of or an `if (0)`.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_sqr(z, x, MPFR_RNDN);
  }

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    mpfr_pow_ui(z, x, 2, MPFR_RNDN);
  }
  double t1 = now_seconds();

  // z is overwritten rather than accumulated, so there is no feedback loop
  // and no drift across iterations.
  printf("prec=%ld elapsed_seconds=%.6f iterations=%d ns_per_op=%.1f\n",
         (long) prec, t1 - t0, iterations,
         (t1 - t0) * 1e9 / iterations);
  printf("prec=%ld final_value=", (long) prec);
  mpfr_out_str(stdout, 10, 0, z, MPFR_RNDN);
  printf("\n");

  mpfr_clear(x);
  mpfr_clear(z);
}

int main(void) {
  // Iteration counts fall as precision rises so each arm takes a broadly
  // comparable wall time.
  run(53, 2000000);
  run(256, 1000000);
  run(1024, 100000);
  return 0;
}
