#include <stdio.h>
#include <stdlib.h>
#include <mpfr.h>

/*
 * NOT a benchmark -- a yes/no probe for whether the mul-by-power-of-two
 * rewrite can match at all.
 *
 * The question it answers: does the tessera matcher see through an mpfr_t
 * operand to the call that defined it? MPFR already performs this rewrite
 * itself when the multiplier is a literal in the call (see the mpfr_mul_ui
 * macro at mpfr.h:1050-1065, which tests __builtin_constant_p and dispatches
 * to mpfr_mul_2si), but it cannot when the multiplier lives in an mpfr_t.
 * Closing that gap is the whole value proposition here, and it depends
 * entirely on the use-def edge from mpfr_set_ui_2exp to mpfr_mul surviving
 * the raising pipeline.
 *
 * Everything is straight-line on purpose: no loop, and the set immediately
 * dominates the use in the same basic block. That is the easiest case the
 * matcher will ever be handed. If it fails here it will fail everywhere, and
 * if it succeeds here the remaining question is only loop-invariance -- a
 * much smaller problem than a general reaching-definition analysis.
 *
 * The rule is written inline rather than in tessera_mpfr_rules.h so that
 * this experiment does not perturb the three real benchmarks that include
 * that header.
 *
 * Note the pattern matches mpfr.set_ui_2exp, not mpfr.set_ui: mpfr_set_ui is
 * a macro (mpfr.h:1034) that forwards to mpfr_set_ui_2exp with e=0, so
 * mpfr_set_ui never reaches the IR as a call and a rule naming it would
 * silently never fire.
 *
 * The multiplier is spelled 1*2^k rather than 1024 so that the shift amount
 * is *bound on the left* and merely reused on the right. Writing the literal
 * 10 directly in the rewrite makes the rule emitter synthesize a fresh
 * llvm.mlir.constant inside the pdl.rewrite region, which PDL rejects --
 * ops created in a rewrite need inferable or constrained result types, and
 * llvm.mlir.constant does not implement InferTypeOpInterface. Binding k
 * sidesteps that entirely: nothing new is created, so no type needs
 * inferring. It also makes the rule match every power of two rather than
 * just 1024, and removes the need for an is_pow2 side condition, since
 * 1*2^k is a power of two by construction.
 *
 * The literal 1 on the left is what makes the rule sound: it pins the
 * mantissa to one, so the matched value really is 2^k and not op*2^k for
 * some other op. It is matched through the isConstantEqualTo native
 * constraint, which compares numeric value while ignoring bit width, so it
 * matches the i64 constant the i64 `op` parameter produces even though the
 * emitter builds the expected attribute as i32.
 */
#pragma optimize "mpfr.mul(rop, x, mpfr.set_ui_2exp(c, 1, k, rnd), rnd) -> mpfr.mul_2si(rop, x, k, rnd)"

int main(void) {
  mpfr_t x, c, z;
  mpfr_init2(x, 512);
  mpfr_init2(c, 512);
  mpfr_init2(z, 512);

  mpfr_const_pi(x, MPFR_RNDN);

  // Force clang to emit mpfr_mul_2si's declaration (and its tessera_op
  // annotation) even though it's never really called here -- the rewrite
  // needs mpfr.mul_2si's tessera.define present in the module to retarget
  // the optimized call to it. See the comment in mpfr_mul_sqr_bench.c for
  // why this must be a dead *call* behind a *volatile* guard rather than an
  // address-of or an `if (0)`.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_mul_2si(z, x, 10, MPFR_RNDN);
  }

  // The pattern under test. These two calls are adjacent and in the same
  // block; c is not written between them and its address does not escape.
  // mpfr_set_ui_2exp is called directly rather than through the mpfr_set_ui
  // macro: c = 1*2^10 = 1024, but written this way the exponent is a literal
  // operand the rule can bind.
  mpfr_set_ui_2exp(c, 1, 10, MPFR_RNDN);
  mpfr_mul(z, x, c, MPFR_RNDN);

  // Printed so nothing here is dead. The rewrite is exact -- multiplying by
  // a power of two only adjusts the exponent -- so this value must be
  // identical whether or not the rule fires. Output tells you nothing about
  // whether it fired; the disassembly does.
  printf("z=");
  mpfr_out_str(stdout, 10, 0, z, MPFR_RNDN);
  printf("\n");

  mpfr_clear(x);
  mpfr_clear(c);
  mpfr_clear(z);
  return 0;
}
