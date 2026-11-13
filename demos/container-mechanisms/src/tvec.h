// Thin non-template wrappers over std containers, annotated for Tessera. The
// members are defined out of line in tvec_impl.h and marked noinline, so the
// calls survive until Tessera sees them, and none hands out a reference to an
// element, so every change to a vector goes through a member call.
//
// tessera_readonly is the older spelling of tessera_unchanged; the clang
// plugin in our reactant-clang build predates the rename and ignores the new
// one (with an unknown-attribute warning).
#ifndef TVEC_H
#define TVEC_H
#include <algorithm>
#include <cstdlib>
#include <vector>

extern "C" __attribute__((tessera_op("c.free(p)"))) void free(void *p) noexcept;

#ifndef NO_RULES
#pragma optimize "if sorted(this), vec.contains(this, x) -> vec.binary_search(this, x)"
#pragma optimize "if sorted(this), vec.sort(this) -> vec.noop(this)"
#pragma optimize "if sorted(this) && unique(this), vec.dedup(this) -> vec.noop(this)"
#pragma optimize "if sorted(this), vec.dedup(this) -> vec.dedup_adjacent(this)"
#pragma optimize "if heap(this), heap.max(this) -> heap.front(this)"
// With no fact, a lookup checks first, so the check can leave a loop that
// doesn't change the vector; a sort or flat-set build checks inside.
#pragma optimize "vec.contains(this, x) -> s = vec.is_sorted(this); r = vec.contains_if(this, s, x); r"
#pragma optimize "vec.sort(this) -> vec.sort_if_needed(this)"
#pragma optimize "fset.build(this, v) -> fset.build_checked(this, v)"
#pragma optimize "if sorted(a) && sorted(b), set.intersect(a, b, out) -> set.intersect_sorted(a, b, out)"
#pragma optimize "if sorted(v) && unique(v), fset.build(this, v) -> fset.build_sorted_unique(this, v)"
#endif

class IntVec {
public:
  __attribute__((tessera_op("vec.push_back(this, x)"))) void push_back(int x);
  __attribute__((tessera_op("vec.size(this)"), tessera_readonly("this"))) long size();
  __attribute__((tessera_op("vec.get(this, i)"), tessera_readonly("this"))) int get(long i);
  __attribute__((tessera_op("vec.sort(this)"), tessera_guarantees("sorted(this)"))) void sort();
  __attribute__((tessera_op("vec.noop(this)"), tessera_readonly("this"))) void noop();
  __attribute__((tessera_op("vec.contains(this, x)"), tessera_readonly("this"))) bool contains(int x);
  __attribute__((tessera_op("vec.binary_search(this, x)"), tessera_assumes("sorted(this)"),
                 tessera_readonly("this"))) bool binary_search(int x);
  __attribute__((tessera_op("vec.dedup(this)"), tessera_guarantees("sorted(this), unique(this)"))) void dedup();
  __attribute__((tessera_op("vec.dedup_adjacent(this)"), tessera_assumes("sorted(this)"),
                 tessera_guarantees("sorted(this), unique(this)"))) void dedup_adjacent();
  // For hoisting: an O(n) check, and a lookup that uses its answer.
  __attribute__((pure_tessera_op("vec.is_sorted(this)"))) int is_sorted();
  __attribute__((tessera_op("vec.contains_if(this, s, x)"), tessera_readonly("this"))) bool contains_if(int s, int x);
  __attribute__((tessera_op("vec.sort_if_needed(this)"), tessera_guarantees("sorted(this)"))) void sort_if_needed();
  // For hoisting: a hash index built into one malloc block, freed with free.
  __attribute__((pure_tessera_op("vec.build_index(this)"))) int *build_index();
  std::vector<int> data;
};

__attribute__((tessera_op("idx.lookup(idx, x)"), tessera_readonly("idx"))) bool index_lookup(int *idx, int x);

class IntHeap {
public:
  __attribute__((tessera_op("heap.push_back(this, x)"))) void push_back(int x);
  __attribute__((tessera_op("heap.make(this)"), tessera_guarantees("heap(this)"))) void make();
  __attribute__((tessera_op("heap.push(this, x)"), tessera_assumes("heap(this)"),
                 tessera_guarantees("heap(this)"))) void push(int x);
  __attribute__((tessera_op("heap.max(this)"), tessera_readonly("this"))) int max();
  __attribute__((tessera_op("heap.front(this)"), tessera_assumes("heap(this)"),
                 tessera_readonly("this"))) int front();
  std::vector<int> data;
};

__attribute__((tessera_op("set.intersect(a, b, out)"), tessera_readonly("a, b"),
               tessera_guarantees("sorted(out) if sorted(a) && sorted(b)")))
void set_intersect(IntVec *a, IntVec *b, IntVec *out);
__attribute__((tessera_op("set.intersect_sorted(a, b, out)"), tessera_assumes("sorted(a), sorted(b)"),
               tessera_readonly("a, b"), tessera_guarantees("sorted(out)")))
void set_intersect_sorted(IntVec *a, IntVec *b, IntVec *out);

class IntFlatSet {
public:
  __attribute__((tessera_op("fset.build(this, v)"), tessera_readonly("v"))) void build(IntVec *v);
  __attribute__((tessera_op("fset.build_sorted_unique(this, v)"), tessera_assumes("sorted(v), unique(v)"),
                 tessera_readonly("v"))) void build_sorted_unique(IntVec *v);
  __attribute__((tessera_op("fset.build_checked(this, v)"), tessera_readonly("v"))) void build_checked(IntVec *v);
  __attribute__((tessera_op("fset.contains(this, x)"), tessera_readonly("this"))) bool contains(int x);
  std::vector<int> data;
};

#include "tvec_impl.h"
#endif
