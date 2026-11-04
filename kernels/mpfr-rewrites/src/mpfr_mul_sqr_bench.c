#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>
#include "tessera_mpfr_rules.h"

/*
 * This benchmark tests the optimization:
 *   mpfr_mul(z, x, x) -> mpfr_sqr(z, x)
 *
 * Compare runtime with tessera annotations enabled and pragma included
 * to the baseline runtime without tessera annotations.
 *
 * Swept across precisions because the payoff is not monotonic in precision
 * and peaks well below the largest sizes. Measured ceilings for the rewrite
 * itself, gcc -O0, same libmpfr.a:
 *
 *   prec     mul(x,x)   sqr    speedup
 *     53         4.4     4.0      1.10x
 *    512        38.4    31.1      1.23x
 *   4096       655.6   660.2      0.99x
 *
 * At large precision mpfr_mul already uses Mulders' mulhigh to compute only
 * the top half of the product, so mpfr_sqr has almost nothing left to save
 * and the two converge. The headroom here is a constant factor, unlike the
 * power-of-two rewrite which changes complexity class -- worth remembering
 * when reading these numbers next to that benchmark's.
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

  // Use a full-mantissa irrational rather than a small integer: 2*2 is
  // exactly representable, so every iteration would take MPFR's exact-result
  // path and skip the rounding work that dominates a realistic call --
  // shortening mul and sqr by different amounts and so distorting the very
  // gap this benchmark measures.
  mpfr_const_pi(x, MPFR_RNDN);

  // Force clang to emit mpfr_sqr's declaration (and its tessera_op
  // annotation) even though it's never really called here -- the
  // mul(x,x)->sqr rewrite rule needs mpfr.sqr's tessera.define present
  // in the module to retarget the optimized call to it. A dead call
  // (rather than taking its address) is used because the raising
  // pipeline's FuncOpRewrite only knows how to convert llvm.call sites
  // referencing an annotated function into tessera.call; a bare
  // llvm.mlir.addressof reference is left dangling once the function is
  // converted to tessera.define. The guard must be volatile: clang's
  // CodeGen constant-folds `if (0)` and drops the arm before IR-gen even
  // at -O0, so the declaration -- and with it the annotation -- would
  // never reach llvm.global.annotations.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_sqr(z, x, MPFR_RNDN);
  }

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    mpfr_mul(z, x, x, MPFR_RNDN);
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
  // comparable wall time: mpfr_mul is roughly 150x more expensive at 4096
  // bits than at 53.
  run(53, 20000000);
  run(256, 10000000);
  run(1024, 1000000);
  return 0;
}
