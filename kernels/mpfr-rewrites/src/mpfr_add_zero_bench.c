#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>

/*
 * This benchmark tests the optimization:
 *   mpfr_add(z, x, c)  ->  mpfr_set(z, x)   where c == 0
 *
 * Compare runtime with tessera annotations enabled and pragma included
 * to the baseline runtime without tessera annotations.
 *
 * Same family as the mul-by--1 rewrite: a constant operand whose value makes
 * the arithmetic unnecessary. It is *not* in the same family as the
 * power-of-two rewrites, and that is the interesting part -- those replace an
 * O(n log n) call with an O(1) exponent tweak, whereas both sides here are
 * O(n): mpfr_add still has to copy x's limbs into z, and so does mpfr_set. So
 * the ceiling is a constant factor -- the addend's special-case dispatch, the
 * exponent-difference and alignment logic in add.c, and one call's overhead --
 * and it should shrink as precision rises and limb copying comes to dominate
 * both sides. Measured, reactant-clang -O2, rcbase against annotated, same
 * libmpfr.a, best of four runs, ns/op:
 *
 *   prec   mpfr_add   mpfr_set   speedup
 *     53        4.3        3.5      1.23x
 *    512        3.9        3.3      1.18x
 *   4096        7.0        6.3      1.11x
 *
 * The predicted shape holds -- the gap narrows as precision rises -- but note
 * how small the whole effect is, and that the absolute numbers barely move
 * from 53 to 4096 bits. Both sides are dominated by call overhead, not by the
 * limb copy, so this is the least valuable rewrite in the suite. It is worth
 * keeping as a correctness exercise for chained value-level matching, not as a
 * performance result. The margins here are within a few tenths of a ns of run
 * to run noise; do not quote them as more precise than they are.
 *
 * Note that MPFR does not shortcut this itself. mpfr_add dispatches on the
 * operand being a singular value (see MPFR_IS_SINGULAR in add.c) and takes a
 * copy path for a zero addend, so it is already the cheap case -- but it is
 * reached through a runtime test on x and y that this rewrite deletes
 * outright. That is the whole margin, which is why it is expected to be small.
 *
 * WHY mpfr_set IS THE RIGHT RHS, AND WHAT IT COSTS TO USE IT
 *
 * The rewrite cannot simply "return x": rop is a destination, and the add
 * still rounds the exact sum into rop's precision, which may be narrower than
 * x's. mpfr_set performs exactly that rounding and returns the same ternary
 * value, so it is the identity-with-rounding that add-by-zero degenerates to.
 *
 * mpfr_set is a macro (src/mpfr.h:1012) expanding to mpfr_set4 with a sign
 * argument read out of the operand at runtime, so it does not reach the IR as
 * a call -- the same trap mpfr_set_ui springs, documented in
 * mpfr_mul_shift_bench.c. Retargeting to mpfr.set4 instead is worse: the rule
 * would have to synthesize that fourth operand inside pdl.rewrite, which is
 * what PDL cannot do. So the macro is #undef'd below and the real exported
 * function is called. This is why mpfr_mul_neg_bench.c's note that mpfr_set is
 * "not usable as a rewrite target" is now out of date -- it is usable, at the
 * price of one #undef in the translation unit. Both arms compile the same
 * source, so the #undef is not a confound.
 *
 * NOT VALUE PRESERVING FOR SIGNED ZERO
 *
 * The rule is unsound on exactly one input. MPFR gives (-0) + (+0) = +0 under
 * every rounding mode but RNDD, while mpfr_set(z, -0) gives -0. The addend
 * here is +0 (mpfr_set_ui_2exp with a zero mantissa sets sign 1), so the two
 * sides disagree when x is a negative zero. Every other input agrees --
 * nonzero, infinities, NaN -- as does the inexact flag, since both sides round
 * the exact value x. x is pi in this benchmark, so final_value must be
 * byte-identical between the two builds; the caveat is about the rule, not
 * about these measurements, and it needs recording before the rule moves into
 * tessera_mpfr_rules.h.
 *
 * The zero is spelled 0*2^0 via mpfr_set_ui_2exp rather than as
 * mpfr_set_ui(c, 0, rnd): with a literal zero that macro (src/mpfr.h:1068)
 * takes a __builtin_constant_p branch that stores _mpfr_sign and _mpfr_exp
 * inline, so no call reaches the IR at all and a rule naming it would silently
 * never fire. The literal 0 in the mantissa position is what makes the pattern
 * sound; the exponent is left free as e, since 0*2^e is zero for every e.
 *
 * The pattern matches the zero in the second operand position only. Writing
 * 0 + x would need a mirrored rule; MPFR's own argument order for the
 * accumulate idiom is add(z, z, term), so the second position is the one worth
 * having.
 *
 * The rule is kept here rather than in tessera_mpfr_rules.h so it does not
 * perturb the benchmarks that include that header. Move it once settled.
 */
#pragma optimize "mpfr.add(rop, x, mpfr.set_ui_2exp(c, 0, e, rnd), rnd) -> mpfr.set(rop, x, rnd)"

/* Must come after mpfr.h. See the discussion above: with the macro in place
   the dead call below emits mpfr_set4, mpfr.set's tessera.define is absent
   from the module, and the rewrite has nothing to retarget to. */
#undef mpfr_set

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

  // A full-mantissa irrational, so the surviving copy is a full-width one
  // rather than a one-limb special case.
  mpfr_const_pi(x, MPFR_RNDN);

  // Force clang to emit mpfr_set's declaration (and its tessera_op
  // annotation) even though it is never really called here -- the rewrite
  // needs mpfr.set's tessera.define present in the module to retarget the
  // optimized call to it. See the comment in mpfr_mul_sqr_bench.c for why
  // this must be a dead *call* behind a *volatile* guard rather than an
  // address-of or an `if (0)`.
  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_set(z, x, MPFR_RNDN);
  }

  // c = 0 * 2^0 = +0, established once *outside* the timing loop. The
  // placement is the point: the def and the use are in different blocks, so
  // the use-def edge has to survive the loop boundary. Setting it adjacent to
  // the add would let the match succeed for a reason the real cases do not
  // share.
  mpfr_set_ui_2exp(c, 0, 0, MPFR_RNDN);

  double t0 = now_seconds();
  for (int i = 0; i < iterations; ++i) {
    mpfr_add(z, x, c, MPFR_RNDN);
  }
  double t1 = now_seconds();

  // z is overwritten rather than accumulated, so there is no feedback loop
  // and no drift across iterations. Adding zero to pi is exact, so
  // final_value must be byte-identical between the annotated and baseline
  // builds.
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
  // Iteration counts fall as precision rises so each arm takes a broadly
  // comparable wall time. The sweep runs out to 4096 rather than stopping at
  // 1024 because the expected result is that the gap *closes* with precision,
  // and that is only visible with a wide enough spread.
  run(53, 20000000);
  run(512, 10000000);
  run(4096, 1000000);
  return 0;
}
