// #31: membership queries on an unchanged vector through a hash index that the
// program builds, uses and frees each query. -DKILL changes the vector in the
// loop, so the index must be rebuilt each query.
#include "tvec.h"
#include "common.h"
int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 100000, m = argc > 2 ? atoi(argv[2]) : 1000;
  IntVec v;
  for (int i = 0; i < n; ++i) v.push_back(next_int(4 * n));
  long hits = 0;
  for (int q = 0; q < m; ++q) {
#ifdef KILL
    v.push_back(q);
#endif
    int *idx = v.build_index();
    hits += index_lookup(idx, next_int(4 * n));
    free(idx);
  }
  printf("s7 n=%d m=%d hits=%ld\n", n, m, hits);
}
