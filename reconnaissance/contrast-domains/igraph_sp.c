#include <igraph.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static unsigned long long s = 88172645463325252ULL;
static unsigned long long rnd() {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}
/* The RHS wrapper a library expert would write: single-source shortest paths on
 * a DAG, O(V+E). */
static igraph_error_t dag_distances(const igraph_t *g, igraph_matrix_t *res,
                                    igraph_int_t src,
                                    const igraph_vector_t *w) {
  igraph_int_t n = igraph_vcount(g);
  igraph_vector_int_t order;
  igraph_vector_int_init(&order, 0);
  igraph_topological_sorting(g, &order, IGRAPH_OUT);
  igraph_inclist_t il;
  igraph_inclist_init(g, &il, IGRAPH_OUT, IGRAPH_LOOPS);
  igraph_matrix_resize(res, 1, n);
  for (igraph_int_t v = 0; v < n; v++)
    MATRIX(*res, 0, v) = IGRAPH_INFINITY;
  MATRIX(*res, 0, src) = 0;
  for (igraph_int_t i = 0; i < n; i++) {
    igraph_int_t u = VECTOR(order)[i];
    double du = MATRIX(*res, 0, u);
    if (du == IGRAPH_INFINITY)
      continue;
    igraph_vector_int_t *inc = igraph_inclist_get(&il, u);
    for (igraph_int_t k = 0; k < igraph_vector_int_size(inc); k++) {
      igraph_int_t e = VECTOR(*inc)[k];
      igraph_int_t v = IGRAPH_TO(g, e);
      double nd = du + VECTOR(*w)[e];
      if (nd < MATRIX(*res, 0, v))
        MATRIX(*res, 0, v) = nd;
    }
  }
  igraph_inclist_destroy(&il);
  igraph_vector_int_destroy(&order);
  return IGRAPH_SUCCESS;
}
static long reach(igraph_matrix_t *a) {
  long c = 0;
  for (igraph_int_t i = 0; i < igraph_matrix_ncol(a); i++)
    if (MATRIX(*a, 0, i) != IGRAPH_INFINITY)
      c++;
  return c;
}
static double maxdiff(igraph_matrix_t *a, igraph_matrix_t *b) {
  double m = 0;
  for (igraph_int_t i = 0; i < igraph_matrix_ncol(a); i++) {
    double x = MATRIX(*a, 0, i), y = MATRIX(*b, 0, i);
    if (x == y)
      continue;
    m = fmax(m, fabs(x - y));
  }
  return m;
}
int main(int argc, char **argv) {
  igraph_int_t n = argc > 1 ? atol(argv[1]) : 1000000,
               m = argc > 2 ? atol(argv[2]) : 5000000;
  igraph_vector_int_t ed;
  igraph_vector_int_init(&ed, 2 * m);
  /* (1) random sparse digraph with unit weights: Dijkstra vs BFS */
  for (igraph_int_t i = 0; i < m; i++) {
    VECTOR(ed)[2 * i] = rnd() % n;
    VECTOR(ed)[2 * i + 1] = rnd() % n;
  }
  igraph_t g;
  igraph_create(&g, &ed, n, IGRAPH_DIRECTED);
  igraph_vector_t w;
  igraph_vector_init(&w, m);
  igraph_vector_fill(&w, 1.0);
  igraph_matrix_t r1, r2;
  igraph_matrix_init(&r1, 0, 0);
  igraph_matrix_init(&r2, 0, 0);
  double t0 = now();
  igraph_distances_dijkstra(&g, &r1, igraph_vss_1(0), igraph_vss_all(), &w,
                            IGRAPH_OUT);
  double t1 = now();
  igraph_distances(&g, NULL, &r2, igraph_vss_1(0), igraph_vss_all(),
                   IGRAPH_OUT);
  double t2 = now();
  printf("unit weights  n=%ld m=%ld: dijkstra %.3fs  bfs %.3fs  speedup %.2fx  "
         "maxdiff %g\n",
         (long)n, (long)m, t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1),
         maxdiff(&r1, &r2));
  igraph_destroy(&g);
  /* (2) random DAG (edges u<v): weights nonneg -> dijkstra vs DAG; weights with
   * negatives -> bellman-ford vs DAG */
  for (igraph_int_t i = 0; i < m; i++) {
    igraph_int_t a, b;
    if (getenv("LOCALDAG")) {
      a = i % (n - 1);
      b = a + 1 + rnd() % (getenv("SPAN") ? atol(getenv("SPAN")) : 50);
      if (b >= n)
        b = n - 1;
    } else {
      a = rnd() % n;
      b = rnd() % n;
      if (a == b)
        b = (a + 1) % n;
      if (a > b) {
        igraph_int_t t = a;
        a = b;
        b = t;
      }
    }
    VECTOR(ed)[2 * i] = a;
    VECTOR(ed)[2 * i + 1] = b;
  }
  igraph_create(&g, &ed, n, IGRAPH_DIRECTED);
  for (igraph_int_t i = 0; i < m; i++)
    VECTOR(w)[i] = 1.0 + (rnd() % 1000);
  t0 = now();
  igraph_distances_dijkstra(&g, &r1, igraph_vss_1(0), igraph_vss_all(), &w,
                            IGRAPH_OUT);
  t1 = now();
  dag_distances(&g, &r2, 0, &w);
  t2 = now();
  printf("reach=%ld ", reach(&r1));
  printf(
      "DAG nonneg    : dijkstra %.3fs  dag %.3fs  speedup %.2fx  maxdiff %g\n",
      t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1), maxdiff(&r1, &r2));
  for (igraph_int_t i = 0; i < m; i++)
    VECTOR(w)
  [i] =
      -(double)(1 +
                (rnd() %
                 1000)); /* longest path / critical path via negated weights */
  t0 = now();
  igraph_error_t e = igraph_distances_bellman_ford(
      &g, &r1, igraph_vss_1(0), igraph_vss_all(), &w, IGRAPH_OUT);
  t1 = now();
  dag_distances(&g, &r2, 0, &w);
  t2 = now();
  printf("DAG negative  : bellman-ford %.3fs (rc=%d)  dag %.3fs  speedup %.1fx "
         " maxdiff %g\n",
         t1 - t0, (int)e, t2 - t1, (t1 - t0) / (t2 - t1), maxdiff(&r1, &r2));
  t0 = now();
  e = igraph_distances_johnson(&g, &r1, igraph_vss_1(0), igraph_vss_all(), &w,
                               IGRAPH_OUT);
  t1 = now();
  printf("DAG negative  : johnson %.3fs (rc=%d)  speedup vs dag %.1fx\n",
         t1 - t0, (int)e, (t1 - t0) / (t2 - t1 > 0 ? (t2 - t1) : 1));
}
