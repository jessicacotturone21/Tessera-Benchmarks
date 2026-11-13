// #7: make a heap, read the max, break it with push_back, restore it with push.
#include "tvec.h"
#include "common.h"
int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 100000;
  IntHeap h;
  for (int i = 0; i < n; ++i) h.push_back(next_int(n));
  h.make();
  long sum = h.max();
  h.push_back(n + 5);
  sum += h.max();
  h.make();
  for (int i = 0; i < 100; ++i) { h.push(next_int(2 * n)); sum += h.max(); }
  printf("s6 n=%d sum=%ld\n", n, sum);
}
