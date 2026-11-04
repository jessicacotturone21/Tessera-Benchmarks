// Membership lookups in a list of IDs: load it, deduplicate it, then ask whether
// each query is in it, with Vec::contains -- a linear scan.
//
// This file has no Tessera annotation. That the list is sorted is in Vec.h,
// along with the rule that turns contains into binary_search. -DMANUAL_BSEARCH
// instead calls binary_search by hand, which is what the rewrite should match.
//
//   lookup_<arm> n [queries] [reps]   prints per rep: n seconds_per_query hits

#include "Vec.h"

#include <cstdio>
#include <cstdlib>
#include <ctime>

static double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static int *raw;
static long n;
static double lookup_seconds;

static Vec load_ids() { return Vec(raw, n); }

static long process(const Vec &queries) {
  Vec ids = load_ids();
  ids.deduplicate(); // ids gets attribute "sorted" from annotation

  double t0 = now();
  long hits = 0;
  for (int q : queries) {
#ifdef MANUAL_BSEARCH
    if (ids.binary_search(q))
#else
    if (ids.contains(q)) // rewritten by Tessera, O(log(n)) per iteration
#endif
      hits++;
  }
  lookup_seconds = now() - t0;
  return hits;
}

int main(int argc, char **argv) {
  n = argc > 1 ? atol(argv[1]) : 100000;
  int nq = argc > 2 ? atoi(argv[2]) : 2000;
  int reps = argc > 3 ? atoi(argv[3]) : 5;

  // IDs and queries from the same range, so about a fifth of the queries hit.
  raw = static_cast<int *>(malloc(sizeof(int) * n));
  int *query_values = static_cast<int *>(malloc(sizeof(int) * nq));
  srand(1);
  for (long i = 0; i < n; i++)
    raw[i] = rand() % (4 * n);
  for (int i = 0; i < nq; i++)
    query_values[i] = rand() % (4 * n);
  Vec queries(query_values, nq);

  for (int r = 0; r < reps; r++) {
    long hits = process(queries);
    printf("%ld %.9g %ld\n", n, lookup_seconds / nq, hits);
  }
  free(raw);
  free(query_values);
  return 0;
}
