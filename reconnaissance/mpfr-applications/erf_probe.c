#include <mpfr.h>
#include <stdio.h>
int main(void) {
  mpfr_t x, y;
  mpfr_inits2(2048, x, y, (mpfr_ptr)0);
  for (int i = 0; i < 12; i++) {
    mpfr_set_d(x, 2.0 + i / 6.0, MPFR_RNDN);
    mpfr_sqrt(x, x, MPFR_RNDN);
    mpfr_erf(y, x, MPFR_RNDN);
    printf("%d ok %.6f\n", i, mpfr_get_d(y, MPFR_RNDN));
  }
  return 0;
}
