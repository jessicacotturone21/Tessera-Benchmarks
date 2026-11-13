// #4/#5: intersect two sorted lists; the result is sorted by the conditional
// guarantee, so a lookup on it can use binary search.
#include "tvec.h"
#include "common.h"
int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 20000;
  IntVec a, b, out;
  for (int i = 0; i < n; ++i) { a.push_back(next_int(4 * n)); b.push_back(next_int(4 * n)); }
  a.sort();
  b.sort();
#ifdef KILL
  b.push_back(-1);
#endif
  set_intersect(&a, &b, &out);
  long hits = 0;
  for (int q = 0; q < 1000; ++q) hits += out.contains(next_int(4 * n));
  printf("s3 n=%d out=%ld hits=%ld\n", n, out.size(), hits);
}
