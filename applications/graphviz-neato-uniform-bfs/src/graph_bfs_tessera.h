// Tessera annotations for Graphviz neato: Dijkstra -> BFS when every edge has
// the same length.
//
// neato's stress layout (lib/neatogen/stress.c) computes all-pairs shortest
// paths by calling dijkstra_f once per vertex whenever the graph declares an
// edge `len` attribute, even when every edge has the same length (for example
// `neato -Elen=1.5`). With one common length w > 0, a breadth-first search
// gives the same distances: the shortest path is the one with fewest edges,
// and its length is w added to itself once per edge, the same float sum
// Dijkstra forms along that path.
//
// Injected with -include and gated by TESSERA_GRAPH_BFS:
//   1  per call:  each dijkstra_f checks the lengths (O(edges)), then runs BFS
//                 or the original Dijkstra.
//   2  amortized: the check is a pure op, tl.uniform_length, so
//                 tessera-hoist-invariant can move it out of a loop that leaves
//                 the graph unchanged; the search then only reads its result.
//
// tessera_readonly is the older spelling of tessera_unchanged; the clang
// plugin in our reactant-clang build predates the rename. Our build also drops
// Clang's own noescape, so "keeps no pointer to the graph" is spelled as an
// annotation.
#ifndef GRAPH_BFS_TESSERA_H
#define GRAPH_BFS_TESSERA_H
#if TESSERA_GRAPH_BFS

#include <float.h>
#include <neatogen/sparsegraph.h>
#include <stdlib.h>

// Graphviz's Dijkstra (lib/neatogen/dijkstra.c): distances from vertex into
// dist[0..n-1], FLT_MAX where unreachable. Reads the graph, writes dist.
__attribute__((tessera_op("gv.dijkstra_f(vertex, graph, n, dist)"),
               tessera_readonly("graph"),
               annotate("tessera_noescape=graph"))) void
dijkstra_f(int vertex, vtx_data *graph, int n, float *dist);

#if TESSERA_GRAPH_BFS == 2
#pragma optimize "gv.dijkstra_f(vertex, graph, n, dist) -> w = tl.uniform_length(graph, n); tl.sssp_given_length(w, vertex, graph, n, dist)"
// stress.c's all-pairs loop, kept out of line so that its loop sees the graph
// as a parameter. The hoisting pass moves the check only if nothing in the
// loop may write the graph; it knows the loop's stores into the distance
// matrix can't reach the graph only if the parameter is `restrict`, which
// stress.c does not say (see README: one-word source change).
__attribute__((noinline)) static float *
compute_weighted_apsp_packed(vtx_data *graph, int n);
#else
#pragma optimize "gv.dijkstra_f(vertex, graph, n, dist) -> tl.sssp_checked(vertex, graph, n, dist)"
#endif

// The original, through a volatile pointer so the rule above does not turn
// the fallback back into a call to the helper.
static void (*volatile tl_dijkstra_f_orig)(int, vtx_data *, int,
                                           float *) = dijkstra_f;

// The length every edge of the n-vertex graph has, if they all have the same
// length w > 0, no edge is a self-loop, and n sums of w stay below FLT_MAX;
// otherwise 0. Reads only. O(vertices + edges).
__attribute__((pure_tessera_op("tl.uniform_length(graph, n)"), noinline)) static float
tl_uniform_length(vtx_data *graph, int n) {
  float w = 0;
  for (int i = 0; i < n; i++) {
    const int *edges = graph[i].edges;
    const float *ewgts = graph[i].ewgts;
    if (!ewgts)
      return 0;
    for (size_t e = 1; e < graph[i].nedges; e++) {
      if (edges[e] == i)
        return 0;
      if (w == 0)
        w = ewgts[e];
      if (ewgts[e] != w)
        return 0;
    }
  }
  if (!(w > 0) || (double)w * (n + 1) >= FLT_MAX / 2)
    return 0;
  return w;
}

// Breadth-first search with every edge of length w: the same dist as
// dijkstra_f, as w is added once per edge along a path with fewest edges.
static void tl_bfs_f(int vertex, vtx_data *graph, int n, float w,
                     float *dist) {
  int *queue = (int *)malloc(sizeof(int) * (size_t)n);
  for (int i = 0; i < n; i++)
    dist[i] = FLT_MAX;
  dist[vertex] = 0;
  queue[0] = vertex;
  int head = 0, tail = 1;
  while (head < tail) {
    int u = queue[head++];
    float d = dist[u] + w;
    for (size_t e = 1; e < graph[u].nedges; e++) {
      int v = graph[u].edges[e];
      if (dist[v] == FLT_MAX) {
        dist[v] = d;
        queue[tail++] = v;
      }
    }
  }
  free(queue);
}

// Per call: check, then BFS or the original.
__attribute__((tessera_op("tl.sssp_checked(vertex, graph, n, dist)"),
               tessera_readonly("graph"),
               annotate("tessera_noescape=graph"), noinline)) static void
tl_sssp_checked(int vertex, vtx_data *graph, int n, float *dist) {
  float w = tl_uniform_length(graph, n);
  if (w > 0)
    tl_bfs_f(vertex, graph, n, w, dist);
  else
    tl_dijkstra_f_orig(vertex, graph, n, dist);
}

// With the check's result w (0: lengths differ): BFS or the original.
__attribute__((tessera_op("tl.sssp_given_length(w, vertex, graph, n, dist)"),
               tessera_readonly("graph"),
               annotate("tessera_noescape=graph"), noinline)) static void
tl_sssp_given_length(float w, int vertex, vtx_data *graph, int n,
                     float *dist) {
  if (w > 0)
    tl_bfs_f(vertex, graph, n, w, dist);
  else
    tl_dijkstra_f_orig(vertex, graph, n, dist);
}

#endif
#endif
