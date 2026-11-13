// #1: sort once, then look up many times. -DKILL adds a push_back after the sort.
#include "tvec.h"
#include "common.h"
int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 100000, m = argc > 2 ? atoi(argv[2]) : 10000;
  IntVec v;
  for (int i = 0; i < n; ++i) v.push_back(next_int(4 * n));
  v.sort();
#ifdef KILL
  v.push_back(-1);
#endif
  long hits = 0;
  for (int q = 0; q < m; ++q) hits += v.contains(next_int(4 * n));
  printf("s1 n=%d m=%d hits=%ld\n", n, m, hits);
}
