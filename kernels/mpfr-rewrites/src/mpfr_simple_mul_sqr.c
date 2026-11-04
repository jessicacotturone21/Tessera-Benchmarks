#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <mpfr.h>
#include "tessera_mpfr_rules.h"

int main(void) {
  mpfr_t x, y;
  mpfr_init2(x, 53);
  mpfr_init2(y, 53);
  mpfr_set_ui(x, 2, MPFR_RNDN);

  static volatile int tessera_never = 0;
  if (tessera_never) {
    mpfr_sqr(y, x, MPFR_RNDN);
  }

  mpfr_mul(y, x, x, MPFR_RNDN);

  mpfr_out_str(stdout, 10, 0, y, MPFR_RNDN);
  printf("\n");

  mpfr_clear(x);
  mpfr_clear(y);
  return 0;
}
