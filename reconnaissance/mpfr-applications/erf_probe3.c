#include <mpfr.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  long p = atol(argv[1]);
  unsigned long v = atol(argv[2]);
  mpfr_t x, y;
  mpfr_inits2(p, x, y, (mpfr_ptr)0);
  mpfr_sqrt_ui(x, v, MPFR_RNDN);
  mpfr_erf(y, x, MPFR_RNDN);
  printf("p=%ld sqrt(%lu) ok\n", p, v);
  return 0;
}
