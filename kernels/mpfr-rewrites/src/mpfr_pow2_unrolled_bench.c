#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <mpfr.h>

/*
 * This benchmark tests the optimization:
 *   mpfr_mul(z, x, c)  ->  mpfr_mul_2si(z, x, k)   where c == 2^k
 *
 * It deliberately mirrors mpfr_pow2_probe.c as closely as possible, because
 * that is the only configuration the rewrite has been observed to fire in:
 * the mul rule (not div), straight-line (not looped), directly in main (not
 * in a helper). Every deviation from it is a way for this to silently stop
 * matching, so the repetitions are unrolled rather than looped and the code
 * stays in main.
 *
 * Two known limits of this shape, both worth stating rather than hiding:
 *   - Unrolled, so it demonstrates the rewrite's payoff, not its generality.
 *     The looped version (mpfr_pow2_scale_bench.c) is the real target and is
 *     blocked on cross-block dataflow through the value-semantics marshalling.
 *   - mul rather than div. Division is where the headroom is largest (50x at
 *     512 bits, 504x at 4096) but the div rule has not been observed firing.
 *
 * Measured ceilings for the mul rewrite, gcc -O0, same libmpfr.a, ns/op:
 *
 *   prec   mpfr_mul(z,x,c)   mpfr_mul_2ui   speedup
 *    512              44.4            4.2     10.6x
 *   1024             137.0            4.4     31.1x
 *
 * Each repetition also pays for the mpfr_set_ui_2exp feeding it (~4ns,
 * identical in both arms), so expect roughly 5x and 16x end to end.
 */
#pragma optimize "mpfr.mul(rop, x, mpfr.set_ui_2exp(c, 1, k, rnd), rnd) -> mpfr.mul_2si(rop, x, k, rnd)"

/* Scale up if the annotated arm approaches gettimeofday's microsecond
   resolution; scale down if compile time through the raising pipeline gets
   painful -- each repetition is a separate site the PDL matcher visits. */
#define REP10(X)   X X X X X X X X X X
#define REP100(X)  REP10(REP10(X))
#define REP1000(X) REP10(REP100(X))

#define PAIR                                  \
  mpfr_set_ui_2exp(c, 1, 10, MPFR_RNDN);      \
  mpfr_mul(z, x, c, MPFR_RNDN);

static double now_seconds(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec + tv.tv_usec / 1000000.0;
}

int main(void) {
  const int reps = 1000;

  /* ---- 512 bits ---- */
  {
    mpfr_t x, c, z;
    mpfr_init2(x, 512);
    mpfr_init2(c, 512);
    mpfr_init2(z, 512);
    mpfr_const_pi(x, MPFR_RNDN);

    // Forces mpfr_mul_2si's declaration -- and its tessera_op annotation --
    // into the module so the rewrite has a tessera.define to retarget to.
    // Must be a dead *call* behind a *volatile* guard; see the comment in
    // mpfr_mul_sqr_bench.c.
    static volatile int tessera_never = 0;
    if (tessera_never) {
      mpfr_mul_2si(z, x, 10, MPFR_RNDN);
    }

    double t0 = now_seconds();
    REP1000(PAIR)
    double t1 = now_seconds();

    printf("prec=512 reps=%d elapsed_seconds=%.6f ns_per_mul=%.1f\n",
           reps, t1 - t0, (t1 - t0) * 1e9 / reps);
    printf("prec=512 final_value=");
    mpfr_out_str(stdout, 10, 0, z, MPFR_RNDN);
    printf("\n");

    mpfr_clear(x); mpfr_clear(c); mpfr_clear(z);
  }

  /* ---- 1024 bits: largest measured gap for the mul rewrite ---- */
  {
    mpfr_t x, c, z;
    mpfr_init2(x, 1024);
    mpfr_init2(c, 1024);
    mpfr_init2(z, 1024);
    mpfr_const_pi(x, MPFR_RNDN);

    double t0 = now_seconds();
    REP1000(PAIR)
    double t1 = now_seconds();

    printf("prec=1024 reps=%d elapsed_seconds=%.6f ns_per_mul=%.1f\n",
           reps, t1 - t0, (t1 - t0) * 1e9 / reps);
    printf("prec=1024 final_value=");
    mpfr_out_str(stdout, 10, 0, z, MPFR_RNDN);
    printf("\n");

    mpfr_clear(x); mpfr_clear(c); mpfr_clear(z);
  }

  return 0;
}
