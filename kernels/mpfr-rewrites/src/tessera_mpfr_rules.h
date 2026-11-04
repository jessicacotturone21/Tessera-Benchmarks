#ifndef TESSERA_MPFR_RULES_H
#define TESSERA_MPFR_RULES_H

/*
 * Pragmas that should be visible to the Reactant/Clang frontend when the
 * benchmark translation unit is compiled.
 */
#pragma optimize "mpfr.mul(rop, x, x, rnd) -> mpfr.sqr(rop, x, rnd)"
#pragma optimize "mpfr.pow_ui(rop, x, 2, rnd) -> mpfr.sqr(rop, x, rnd)"
#pragma optimize "mpfr.add(rop, mpfr.mul(t, x, y, rnd), z, rnd) -> mpfr.fma(rop, x, y, z, rnd)"
#pragma optimize "mpfr.div(rop, x, mpfr.set_ui_2exp(c, 1, k, rnd), rnd) -> mpfr.div_2si(rop, x, k, rnd)"
#pragma optimize "mpfr.mul(rop, x, mpfr.set_ui_2exp(c, 1, k, rnd), rnd) -> mpfr.mul_2si(rop, x, k, rnd)"

#endif
