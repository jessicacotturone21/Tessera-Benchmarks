// #1/#16 with no fact: the vector comes from a function Tessera knows nothing
// about. The splitting rule turns contains into is_sorted + contains_if, and
// the check can leave the loop. -DKILL changes the vector in the loop, so the
// check must stay.
#include "tvec.h"
#include "common.h"
__attribute__((noinline)) static void fill(IntVec &v, int n) {
  for (int i = 0; i < n; ++i) v.data.push_back(2 * i);
}
int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 100000, m = argc > 2 ? atoi(argv[2]) : 10000;
  IntVec v;
  fill(v, n);
  long hits = 0;
  for (int q = 0; q < m; ++q) {
#ifdef KILL
    v.push_back(4 * n + q);
#endif
    hits += v.contains(next_int(4 * n));
  }
  printf("s1b n=%d m=%d hits=%ld\n", n, m, hits);
}
