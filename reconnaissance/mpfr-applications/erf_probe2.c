#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  long p = atol(argv[1]);
  double v = atof(argv[2]);
  mpfr_t x, y;
  mpfr_inits2(p, x, y, (mpfr_ptr)0);
  mpfr_set_d(x, v, MPFR_RNDN);
  mpfr_erf(y, x, MPFR_RNDN);
  printf("p=%ld x=%g ok %.6f\n", p, v, mpfr_get_d(y, MPFR_RNDN));
  return 0;
}
