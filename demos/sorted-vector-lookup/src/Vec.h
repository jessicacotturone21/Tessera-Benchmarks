#ifndef VEC_H
#define VEC_H

// A small vector of ints whose header says which calls keep it sorted.
//
// deduplicate() guarantees the vector is sorted, remove_if() keeps it sorted,
// and get_element() and size() only read it. Anything else given the vector --
// push_back, set, or a function the header knows nothing about -- may break it.
// With that, the rule below turns contains() (a linear scan) into
// binary_search() wherever Tessera can show the vector is sorted, in a program
// that has no annotations of its own.
//
// Sortedness has no cheap run-time check (is_sorted costs as much as the
// linear scan it would save), so the rule fires only when the fact is proven.
//
// The members are defined in Vec.cpp, not here, so that each call survives to
// Tessera instead of being inlined; and the data is private, so the only way to
// change the vector is a call Tessera sees. begin() and end() are the exception:
// they only read, and are inlined for the range-for. Annotations are on with
// -DVEC_ENABLE_TESSERA_ANNOTATIONS.

#ifdef VEC_ENABLE_TESSERA_ANNOTATIONS
#define VEC_ANNOTATE(...) __attribute__((__VA_ARGS__))
#pragma optimize "if sorted(v), vec.contains(v, x) -> vec.binary_search(v, x)"
#else
#define VEC_ANNOTATE(...)
#endif

class Vec {
public:
  Vec();
  // A copy of xs[0..n).
  Vec(const int *xs, long n);
  ~Vec();
  Vec(const Vec &) = delete;
  Vec &operator=(const Vec &) = delete;

  // Sorts the vector and removes its duplicates.
  VEC_ANNOTATE(tessera_guarantees("sorted(this)"))
  void deduplicate();

  // Removes the elements pred is true of, keeping the others in order.
  VEC_ANNOTATE(tessera_preserves("sorted", "this"))
  void remove_if(bool (*pred)(int));

  void push_back(int x);
  void set(long i, int x);

  VEC_ANNOTATE(tessera_unchanged("this"))
  long size() const;

  VEC_ANNOTATE(tessera_unchanged("this"))
  int get_element(int index);

  // Whether x is in the vector, by a linear scan.
  VEC_ANNOTATE(tessera_op("vec.contains(this, x)"), tessera_unchanged("this"))
  bool contains(int x);

  // Whether x is in the vector, by a binary search. The vector must be sorted.
  VEC_ANNOTATE(tessera_op("vec.binary_search(this, x)"), tessera_unchanged("this"),
               tessera_assumes("sorted(this)"))
  bool binary_search(int x);

  const int *begin() const { return data_; }
  const int *end() const { return data_ + size_; }

private:
  int *data_;
  long size_, cap_;
};

#endif
