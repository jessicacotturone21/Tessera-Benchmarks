// Out-of-line definitions for tvec.h. Included once per program.
#define TV __attribute__((noinline))
TV void IntVec::push_back(int x) { data.push_back(x); }
TV long IntVec::size() { return (long)data.size(); }
TV int IntVec::get(long i) { return data[i]; }
TV void IntVec::sort() { std::sort(data.begin(), data.end()); }
TV void IntVec::noop() {}
TV bool IntVec::contains(int x) { return std::find(data.begin(), data.end(), x) != data.end(); }
TV bool IntVec::binary_search(int x) { return std::binary_search(data.begin(), data.end(), x); }
TV void IntVec::dedup() {
  std::sort(data.begin(), data.end());
  data.erase(std::unique(data.begin(), data.end()), data.end());
}
TV void IntVec::dedup_adjacent() { data.erase(std::unique(data.begin(), data.end()), data.end()); }
TV int IntVec::is_sorted() { return std::is_sorted(data.begin(), data.end()); }
// Calls no member, so no rule rewrites what it does.
TV bool IntVec::contains_if(int s, int x) {
  return s ? std::binary_search(data.begin(), data.end(), x)
           : std::find(data.begin(), data.end(), x) != data.end();
}
TV void IntVec::sort_if_needed() {
  if (!std::is_sorted(data.begin(), data.end())) std::sort(data.begin(), data.end());
}
// Open addressing, capacity a power of two at least 2n; slot 0 holds the mask.
TV int *IntVec::build_index() {
  size_t cap = 2;
  while (cap < 2 * data.size()) cap *= 2;
  int *idx = (int *)malloc(sizeof(int) * (2 * cap + 1));
  idx[0] = (int)(cap - 1);
  for (size_t i = 0; i < cap; ++i) idx[1 + 2 * i] = 0;
  for (int x : data) {
    size_t h = ((unsigned)x * 2654435761u) & (cap - 1);
    while (idx[1 + 2 * h] && idx[2 + 2 * h] != x) h = (h + 1) & (cap - 1);
    idx[1 + 2 * h] = 1; idx[2 + 2 * h] = x;
  }
  return idx;
}
TV bool index_lookup(int *idx, int x) {
  size_t mask = (size_t)idx[0], h = ((unsigned)x * 2654435761u) & mask;
  while (idx[1 + 2 * h]) { if (idx[2 + 2 * h] == x) return true; h = (h + 1) & mask; }
  return false;
}
TV void IntHeap::push_back(int x) { data.push_back(x); }
TV void IntHeap::make() { std::make_heap(data.begin(), data.end()); }
TV void IntHeap::push(int x) { data.push_back(x); std::push_heap(data.begin(), data.end()); }
TV int IntHeap::max() { return *std::max_element(data.begin(), data.end()); }
TV int IntHeap::front() { return data.front(); }
TV void set_intersect(IntVec *a, IntVec *b, IntVec *out) {
  out->data.clear();
  for (int x : a->data)
    if (std::find(b->data.begin(), b->data.end(), x) != b->data.end()) out->data.push_back(x);
}
// Same result as set_intersect, every element of a also in b, but with a
// binary search in b.
TV void set_intersect_sorted(IntVec *a, IntVec *b, IntVec *out) {
  out->data.clear();
  for (int x : a->data)
    if (std::binary_search(b->data.begin(), b->data.end(), x)) out->data.push_back(x);
}
TV void IntFlatSet::build(IntVec *v) {
  data = v->data;
  std::sort(data.begin(), data.end());
  data.erase(std::unique(data.begin(), data.end()), data.end());
}
TV void IntFlatSet::build_sorted_unique(IntVec *v) { data = v->data; }
TV void IntFlatSet::build_checked(IntVec *v) {
  data = v->data;
  if (std::adjacent_find(data.begin(), data.end(), [](int a, int b) { return a >= b; }) != data.end()) {
    std::sort(data.begin(), data.end());
    data.erase(std::unique(data.begin(), data.end()), data.end());
  }
}
TV bool IntFlatSet::contains(int x) { return std::binary_search(data.begin(), data.end(), x); }
