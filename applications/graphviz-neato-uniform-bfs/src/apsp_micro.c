// What the length check costs, per call and amortized, next to the searches.
//
// Reads a graph with Graphviz's cgraph, builds neato's adjacency (vtx_data:
// undirected, edges[0] is the vertex itself, no self-loops, one entry per
// neighbor) with every length w, and runs single-source shortest paths from
// the first `sources` vertices five ways:
//   dijkstra   Graphviz's dijkstra_f (the program as shipped)
//   per-call   tl_sssp_checked: check + BFS on every call (the tessera arm)
//   amortized  tl_uniform_length once, then BFS (tessera-hoist, manual)
//   bfs        BFS alone (no check)
//   check      tl_uniform_length alone, once per source
// and checks that BFS and Dijkstra give the same distances bit for bit. With
// `mixed`, one edge gets length 2w, so the check fails and the helper falls
// back to Dijkstra (the edge read last, so the check scans the whole graph
// first); per-call then shows what the check adds to a Dijkstra call.
//   apsp_micro <graph> <w> <sources> [mixed]
#define TESSERA_GRAPH_BFS 1
#include "graph_bfs_tessera.h"
#include <cgraph/cgraph.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
  if (argc < 4)
    return fprintf(stderr, "usage: %s graph w sources [mixed]\n", argv[0]), 2;
  FILE *f = fopen(argv[1], "r");
  Agraph_t *g = f ? agread(f, NULL) : NULL;
  if (!g)
    return fprintf(stderr, "cannot read %s\n", argv[1]), 1;
  float w = (float)atof(argv[2]);
  int n = agnnodes(g), sources = atoi(argv[3]);
  int mixed = argc > 4 && !strcmp(argv[4], "mixed");
  if (sources > n)
    sources = n;
  typedef struct {
    Agrec_t h;
    int id;
  } rec_t;
  int i = 0;
  Agnode_t **node = calloc(n, sizeof *node);
  for (Agnode_t *v = agfstnode(g); v; v = agnxtnode(g, v)) {
    ((rec_t *)agbindrec(v, "micro", sizeof(rec_t), 0))->id = i;
    node[i++] = v;
  }
  // Neighbors, deduplicated and without self-loops, as neatoinit builds them.
  vtx_data *graph = calloc(n, sizeof *graph);
  int *mark = calloc(n, sizeof *mark);
  size_t m = 0;
  for (i = 0; i < n; i++) {
    int cap = 1 + agdegree(g, node[i], 1, 1);
    graph[i].edges = malloc(sizeof(int) * cap);
    graph[i].ewgts = malloc(sizeof(float) * cap);
    graph[i].edges[0] = i;
    graph[i].ewgts[0] = 0;
    graph[i].nedges = 1;
    for (Agedge_t *e = agfstedge(g, node[i]); e; e = agnxtedge(g, e, node[i])) {
      Agnode_t *o = aghead(e) == node[i] ? agtail(e) : aghead(e);
      int j = ((rec_t *)aggetrec(o, "micro", 0))->id;
      if (j == i || mark[j] == i + 1)
        continue;
      mark[j] = i + 1;
      graph[i].edges[graph[i].nedges] = j;
      graph[i].ewgts[graph[i].nedges++] = w;
      m++;
    }
  }
  // The last edge the check reads, so it scans everything before failing.
  if (mixed)
    for (i = n - 1; i >= 0; i--)
      if (graph[i].nedges > 1) {
        graph[i].ewgts[graph[i].nedges - 1] = 2 * w;
        break;
      }
  float *d1 = malloc(sizeof(float) * n), *d2 = malloc(sizeof(float) * n);
  // The helper's distances against Dijkstra's, bit for bit, from every source.
  int same = 1;
  for (int s = 0; s < sources; s++) {
    dijkstra_f(s, graph, n, d1);
    tl_sssp_checked(s, graph, n, d2);
    same &= !memcmp(d1, d2, sizeof(float) * n);
  }
  volatile float sink = 0;
  double t0, best[5] = {1e30, 1e30, 1e30, 1e30, 1e30};
  for (int rep = 0; rep < 3; rep++) {
    t0 = now();
    for (int s = 0; s < sources; s++)
      dijkstra_f(s, graph, n, d1), sink += d1[n - 1];
    best[0] = fmin(best[0], now() - t0);
    t0 = now();
    for (int s = 0; s < sources; s++)
      tl_sssp_checked(s, graph, n, d2), sink += d2[n - 1];
    best[1] = fmin(best[1], now() - t0);
    t0 = now();
    float u = tl_uniform_length(graph, n);
    for (int s = 0; s < sources; s++)
      tl_sssp_given_length(u, s, graph, n, d2), sink += d2[n - 1];
    best[2] = fmin(best[2], now() - t0);
    t0 = now();
    for (int s = 0; s < sources; s++)
      tl_bfs_f(s, graph, n, w, d2), sink += d2[n - 1];
    best[3] = fmin(best[3], now() - t0);
    t0 = now();
    for (int s = 0; s < sources; s++)
      sink += tl_uniform_length(graph, n);
    best[4] = fmin(best[4], now() - t0);
  }
  const char *base =
      strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
  printf("%-10s n=%d m=%zu sources=%d %-7s dijkstra %.4f  per-call %.4f  "
         "amortized %.4f  bfs-only %.4f  check-only %.4f s (%.1f us/check)  "
         "distances %s\n",
         base, n, m, sources, mixed ? "mixed" : "uniform", best[0], best[1],
         best[2], best[3], best[4], 1e6 * best[4] / sources,
         same ? "identical" : "DIFFER");
  return 0;
}
