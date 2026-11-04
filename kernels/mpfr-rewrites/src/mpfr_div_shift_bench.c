#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>
#include "tessera_mpfr_rules.h"

/*
 * This benchmark tests the optimization:
 *   mpfr_div(z, x, c)  ->  mpfr_div_2si(z, x, k)   where c == 2^k
 *
 * Compare runtime with tessera annotations enabled and pragma included
 * to the baseline runtime without tessera annotations.
 *
 * Why this rewrite and not the mul/sqr family: mpfr_div_2si only adjusts the
 * exponent (see mpfr_mul_2si in mpfr/src/mul_2si.c -- MPFR_SETRAW plus
 * MPFR_SET_EXP, no mantissa arithmetic), while mpfr_div runs the full general
 * divider. MPFR has no power-of-two fast path in mpfr_div; the
 * mpfr_powerof2_raw call in div.c is overflow bookkeeping, not a shortcut.
 * So this is the one rewrite in this suite that changes complexity class
 * rather than shaving a constant factor. Measured ceilings, gcc -O0, same
 * libmpfr.a, ns/op:
 *
 *   prec   mpfr_div   mpfr_div_2si   speedup
 *    512      187.6            3.7      50.7x
 *   4096     3932.9            7.8     504.2x
 *
 * MPFR already performs exactly this rewrite when the divisor is a literal
 * in the call -- see the mpfr_div_ui macro at mpfr.h:1059-1064, which tests
 * __builtin_constant_p and dispatches to mpfr_mul_2si. What it cannot do is
 * see through an mpfr_t whose *value* is a power of two, because cpp has no
 * access to the value. That is the gap this rule closes, and it is why the
 * benchmark divides by an mpfr_t rather than by a literal: dividing by a
 * literal would measure the macro, not tessera.
 *
 * The rules are kept here rather than in tessera_mpfr_rules.h so that
 * they do not perturb the three benchmarks that include that header. Move
 * them once the rewrite has settled.
 *
 * The multiplier is spelled 1*2^k via mpfr_set_ui_2exp rather than as a
 * decimal constant so that k is bound on the left and merely reused on the
 * right. That keeps the rewrite from having to synthesize a constant, which
 * PDL rejects inside pdl.rewrite (llvm.mlir.constant has no
 * InferTypeOpInterface), and it makes the rule match every power of two
 * rather than one hardcoded value. The literal 1 is what makes it sound: it
 * pins the mantissa, so the matched value is exactly 2^k rather than
 * op*2^k for an arbitrary op.
 *
 * Note the pattern names mpfr.set_ui_2exp, not mpfr.set_ui: mpfr_set_ui is a
 * macro (mpfr.h:1034) forwarding to mpfr_set_ui_2exp, so mpfr_set_ui never
 * reaches the IR as a call and a rule naming it would silently never fire.
 */
static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

static void run(mpfr_prec_t prec, int iterations) {
  mpfr_t x, c, z;
  mpfr_init2(x, prec);
  mpfr_init2(c, prec);
  mpfr_init2(z, prec);

  // A full-mantissa irrational, so the divide does the rounding work that
  // dominates a realistic call rather than taking an exact-result shortcut.
  mpfr_const_pi(x, MPFR_RNDN);

  // Force clang to emit mpfr_div_2si's declaration (and its tessera_op
  // annotation) even though it is never really called here -- the rewrite
  // needs mpfr.div_2si's tessera.define present in the module to retarget
  // the optimized call to it. See mpfr_mul_sqr_bench.c for why this must be
  // a dead *call* behind a *volatile* guard rather than an address-of or an
  // `if (0)`.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_div_2si(z, x, 10, MPFR_RNDN);
  }

  // c = 1 * 2^10 = 1024, set once *outside* the timing loop. This placement
  // is the point of the benchmark on two counts. It is how real numerical
  // code scales by a power of two -- the factor is established once and
  // applied many times -- so the rewrite is not just folding a constant
  // handed to it on the previous line. And it is the case that actually
  // stresses the matcher: the def and the use are in different blocks, so
  // the use-def edge has to survive the loop boundary, which is precisely
  // where the value-semantics round-trip through c's alloca reappeared
  // during bring-up.

  mpfr_set_ui_2exp(c, 1, 10, MPFR_RNDN);

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    mpfr_div(z, x, c, MPFR_RNDN);
  }
  double t1 = now_seconds();

  // z is overwritten rather than accumulated, so there is no feedback loop
  // and no drift toward zero over the iteration count.
  printf("prec=%ld elapsed_seconds=%.6f iterations=%d ns_per_op=%.1f\n",
         (long) prec, t1 - t0, iterations,
         (t1 - t0) * 1e9 / iterations);
  printf("prec=%ld final_value=", (long) prec);
  mpfr_out_str(stdout, 10, 0, z, MPFR_RNDN);
  printf("\n");

  mpfr_clear(x);
  mpfr_clear(c);
  mpfr_clear(z);
}

int main(void) {
  // Iteration counts differ so the *baseline* arm takes a comparable time at
  // both precisions: mpfr_div is roughly 21x more expensive at 4096 bits
  // than at 512. The annotated arm should be flat at a few ns/op either way,
  // since div_2si does no mantissa work and so barely depends on precision.
  run(53, 20000000);
  run(256, 10000000);
  run(1024, 1000000);
  return 0;
}
