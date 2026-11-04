#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>
#include "tessera_mpfr_rules.h"

/*
 * This benchmark tests the optimization:
 *   mpfr_mul(t, x, y); mpfr_add(z, t, w) -> mpfr_fma(z, x, y, w)
 *
 * Compare runtime with tessera annotations enabled and pragma included
 * to the baseline runtime without tessera annotations.
 *
 * Expect this one to come out flat or negative, and that is the point of
 * including it. Measured ceilings for the rewrite itself, gcc -O0, same
 * libmpfr.a:
 *
 *   prec     mul+add     fma    speedup
 *     53         9.6    13.3      0.73x
 *    512        61.8    61.2      1.02x
 *   4096      1285.8  1339.9      0.96x
 *
 * mpfr_fma is not a cheaper primitive -- it is a more expensive one. To round
 * only once it must form the *exact* 2n-limb product (mpn_mul_n into a
 * double-width temporary, see fma.c) and then add against that wider operand,
 * whereas mpfr_mul computes only the truncated top half via Mulders' mulhigh
 * and the following add is plain width. Fusing saves one call's overhead and
 * pays for a wider product; those roughly cancel.
 *
 * So this rewrite is an *accuracy* optimization, not a throughput one. It is
 * kept as a benchmark because the negative result is worth reporting: it
 * shows that MPFR's fused entry points exist for correct rounding rather than
 * for speed, and that only rewrites which change complexity class -- like the
 * power-of-two scaling one -- actually pay.
 *
 * Note this rewrite is also the one benchmark here that is not value
 * preserving: mul-then-add rounds twice, fma once, so final_value can differ
 * in the last ulp between the two builds. At 512 bits with these inputs they
 * happen to agree, but at 64 and 256 bits they do not, so the two builds'
 * final_value lines cannot be diffed for equality the way the others' can.
 */

static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

static void run(mpfr_prec_t prec, int iterations) {
  mpfr_t x, y, w, t, z;
  mpfr_init2(x, prec);
  mpfr_init2(y, prec);
  mpfr_init2(w, prec);
  mpfr_init2(t, prec);
  mpfr_init2(z, prec);

  // Full-mantissa irrationals rather than small integers: products and sums
  // of small integers are exactly representable, so every iteration would
  // take MPFR's exact-result path and skip the rounding work that dominates
  // a realistic call. Three distinct constants also keep x and y from
  // matching, which would otherwise let the mul(rop,x,x)->sqr rule in the
  // shared pragma header fire here and confound the measurement.
  mpfr_const_pi(x, MPFR_RNDN);
  mpfr_const_euler(y, MPFR_RNDN);
  mpfr_const_log2(w, MPFR_RNDN);

  // Force clang to emit mpfr_fma's declaration (and its tessera_op
  // annotation) even though it's never really called here: the rewrite needs
  // mpfr.fma's tessera.define present in the module to retarget to. See the
  // comment in mpfr_mul_sqr_bench.c for why this must be a dead *call* behind
  // a *volatile* guard rather than an address-of or an `if (0)`.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_fma(z, x, y, w, MPFR_RNDN);
  }

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    // t must not be read after the add: fusing collapses the two roundings
    // into one and leaves no separately-rounded intermediate to observe, so
    // a live t would make the rewrite invalid and the rule should decline
    // to fire.
    mpfr_mul(t, x, y, MPFR_RNDN);
    mpfr_add(z, t, w, MPFR_RNDN);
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
  mpfr_clear(y);
  mpfr_clear(w);
  mpfr_clear(t);
  mpfr_clear(z);
}

int main(void) {
  // Iteration counts fall as precision rises so each arm takes a broadly
  // comparable wall time. ns_per_op counts the mul+add pair as one op, so it
  // is directly comparable against fma's single call.
  run(53, 20000000);
  run(256, 10000000);
  run(1024, 1000000);
  return 0;
}
