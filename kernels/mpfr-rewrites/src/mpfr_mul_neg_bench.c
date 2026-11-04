 #include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>

/*
 * This benchmark tests the optimization:
 *   mpfr_mul(z, x, c)  ->  mpfr_neg(z, x)   where c == -1
 *
 * Compare runtime with tessera annotations enabled and pragma included
 * to the baseline runtime without tessera annotations.
 *
 * Same family as the power-of-two scaling rewrite: a constant operand whose
 * value makes the multiply unnecessary, so an O(n log n) call collapses to an
 * O(n) one. Measured ceilings, gcc -O0, same libmpfr.a:
 *
 *   prec   mul(x,-1)   neg    speedup
 *     53         4.0   3.8      1.07x
 *    512        45.4   3.5     13.08x
 *   4096        87.9   6.8     13.01x
 *
 * The 53-bit row is flat because at one limb there is barely any mantissa
 * work to skip. Note also that mul(x,-1) is much cheaper at 4096 bits than a
 * general multiply (87.9ns against ~656ns for mul(x,x)): +-1 is a power of
 * two, so mpfr_mul already shortcuts part of the work. Even so, mpfr_neg only
 * flips a sign and copies, which is 13x less.
 *
 * The constant is built as -(1*2^0) rather than written as the literal -1
 * because the rule lexer does not accept negative literals. That turns out to
 * demonstrate more, not less: the pattern has to follow the constant through
 * *two* producing calls -- set_ui_2exp, then neg -- to establish that what
 * reaches the multiply is -1. The power-of-two rule only ever traced one hop,
 * so this exercises the value-level dataflow composing across a chain, which
 * is the part a preprocessor macro fundamentally cannot do. If negative
 * literals are added to the lexer later, the shorter spelling
 * mpfr_set_si_2exp(c, -1, 0, rnd) becomes available, but it would test less.
 *
 * The companion identity, multiplication by +1, needs no rule of its own:
 * spelled as mpfr_set_ui_2exp(c, 1, 0, rnd) it is 1*2^0, so the existing
 * power-of-two rule already rewrites it to mpfr_mul_2si(z, x, 0), which costs
 * the same as a copy.
 *
 * mpfr_set is awkward as a rewrite target, incidentally: it is a macro
 * (mpfr.h:1012) expanding to mpfr_set4 with a sign argument read out of the
 * operand at runtime, so it never reaches the IR as a call and the rewrite
 * would have no way to supply that argument. It can be used anyway by
 * #undef'ing the macro in the translation unit and calling the real exported
 * function -- see mpfr_add_zero_bench.c, which needs it.
 *
 * The rule is kept here rather than in tessera_mpfr_rules.h so it does not
 * perturb the benchmarks that include that header. Move it once settled.
 */
#pragma optimize "mpfr.mul(rop, x, mpfr.neg(c, mpfr.set_ui_2exp(one, 1, 0, rnd), rnd), rnd) -> mpfr.neg(rop, x, rnd)"

static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

static void run(mpfr_prec_t prec, int iterations) {
  mpfr_t x, one, c, z;
  mpfr_init2(x, prec);
  mpfr_init2(one, prec);
  mpfr_init2(c, prec);
  mpfr_init2(z, prec);

  // A full-mantissa irrational, so the multiply does the rounding work that
  // dominates a realistic call rather than taking an exact-result shortcut.
  mpfr_const_pi(x, MPFR_RNDN);

  // Force clang to emit mpfr_neg's declaration (and its tessera_op
  // annotation). Unlike the other benchmarks this is not strictly required --
  // mpfr_neg is genuinely called below to build the constant, so its
  // tessera.define is in the module either way -- but it is kept so the
  // benchmark still works if that setup is ever rewritten. See the comment in
  // mpfr_mul_sqr_bench.c for why the guard must be a dead *call* behind a
  // *volatile* test.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_neg(z, x, MPFR_RNDN);
  }

  // c = -(1 * 2^0) = -1, established once outside the timing loop. Both hops
  // sit outside the loop while the multiply is inside, so the chain the rule
  // follows has to survive the loop boundary rather than sitting adjacent to
  // its use.
  mpfr_set_ui_2exp(one, 1, 0, MPFR_RNDN);
  mpfr_neg(c, one, MPFR_RNDN);

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    mpfr_mul(z, x, c, MPFR_RNDN);
  }
  double t1 = now_seconds();

  // z is overwritten rather than accumulated, so there is no feedback loop
  // and no drift across iterations. Negation is exact, so final_value must be
  // byte-identical between the annotated and baseline builds.
  printf("prec=%ld elapsed_seconds=%.6f iterations=%d ns_per_op=%.1f\n",
         (long) prec, t1 - t0, iterations,
         (t1 - t0) * 1e9 / iterations);
  printf("prec=%ld final_value=", (long) prec);
  mpfr_out_str(stdout, 10, 0, z, MPFR_RNDN);
  printf("\n");

  mpfr_clear(x);
  mpfr_clear(one);
  mpfr_clear(c);
  mpfr_clear(z);
}

int main(void) {
  run(53, 20000000);
  run(256, 10000000);
  run(1024, 1000000);
  return 0;
}
