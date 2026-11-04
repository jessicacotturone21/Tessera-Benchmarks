// A vector a call stores a pointer to, then changed through what holds that
// pointer by a call that isn't given the vector. Run by ../test.sh like
// rewrites.cpp.
//
// Storing the address directly (`escaped = &ids`, address_escapes in
// rewrites.cpp) ends the fact. These cases give the address to a call
// instead, which may store it inside another object, as KSPSetOperators
// stores A inside the KSP. That object is then a holder of the vector: a call
// given it can reach the vector. Any call, annotated or not, may store any
// pointer it is given, unless the parameter is marked noescape. Leaving
// noescape out only loses rewrites.

#include "Vec.h"

// Without annotations, nothing is rewritten.
// NOANNOT-NOT: call {{.*}}@_ZN3Vec13binary_searchEi

// Something that can hold a pointer to a vector.
struct Registry {
  Vec *v;
};

// Stores a pointer to the vector in the registry; says nothing about either.
void register_in(Registry &r, Vec &v);
// Stores a pointer to the vector in the registry, and doesn't change the
// vector now: tessera_unchanged is true of the call itself, not of what a later
// call does through the registry.
VEC_ANNOTATE(tessera_unchanged("v"))
void watch(Registry &r, Vec &v);
// The same, by pointer.
VEC_ANNOTATE(tessera_unchanged("v"))
void watch_ptr(Registry &r, Vec *v);
// Doesn't change the vector, and holds on to no pointer to it.
VEC_ANNOTATE(tessera_unchanged("v"))
void look(Registry &r, VEC_ANNOTATE(noescape) Vec &v);
// Sets the vector up using the registry, and holds on to no pointer to it. No
// tessera annotation: noescape counts on its own.
void prepare(Registry &r, VEC_ANNOTATE(noescape) Vec &v);
// Changes the vector the registry holds, say by push_back(-1).
void touch(Registry &r);
// Reads the registry and what it holds, and says so.
VEC_ANNOTATE(tessera_unchanged("r"))
void inspect(Registry &r);
// Creates a vector in *out, as MatCreate(comm, &A) creates a Mat.
void create_ids(Vec **out, const int *q, int nq);

// Stored in the registry before it is sorted, changed through it after.
// CHECK-LABEL: define {{.*}}@stored_before_fact(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int stored_before_fact(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  register_in(r, ids);
  ids.deduplicate();
  touch(r);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Stored, after it is sorted, by a call that leaves the vector unchanged.
// CHECK-LABEL: define {{.*}}@stored_by_unchanging_call(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int stored_by_unchanging_call(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  ids.deduplicate();
  watch(r, ids);
  touch(r);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// The same with a handle, as PETSc's Mat is: a pointer in a local variable,
// filled in by a call given its address.
// CHECK-LABEL: define {{.*}}@handle_stored_by_unchanging_call(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int handle_stored_by_unchanging_call(const int *q, int nq) {
  Vec *ids;
  create_ids(&ids, q, nq);
  Registry r;
  ids->deduplicate();
  watch_ptr(r, ids);
  touch(r);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids->contains(q[i]);
  return hits;
}

// Control: stored by a call that isn't annotated, after it is sorted. That
// call itself ends the fact.
// CHECK-LABEL: define {{.*}}@stored_by_unannotated_call(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int stored_by_unannotated_call(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  ids.deduplicate();
  register_in(r, ids);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Control: stored, but nothing changes it after, so rewriting is right.
// CHECK-LABEL: define {{.*}}@stored_never_changed(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int stored_never_changed(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  ids.deduplicate();
  watch(r, ids);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Control: a call that leaves the holder unchanged changes nothing it holds.
// CHECK-LABEL: define {{.*}}@holder_unchanged(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int holder_unchanged(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  register_in(r, ids);
  ids.deduplicate();
  inspect(r);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Control: a call given the vector noescape stores no pointer to it, so the
// registry holds nothing.
// CHECK-LABEL: define {{.*}}@noescape_stores_nothing(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int noescape_stores_nothing(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  ids.deduplicate();
  look(r, ids);
  touch(r);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Control: given the vector noescape before it is sorted, by a call with no
// tessera annotation, so the registry holds nothing.
// CHECK-LABEL: define {{.*}}@noescape_before_fact(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int noescape_before_fact(const int *q, int nq) {
  Vec ids(q, nq);
  Registry r;
  prepare(r, ids);
  ids.deduplicate();
  touch(r);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Control for the handle case: nothing changes it, so rewriting is right.
// CHECK-LABEL: define {{.*}}@handle_never_changed(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int handle_never_changed(const int *q, int nq) {
  Vec *ids;
  create_ids(&ids, q, nq);
  ids->deduplicate();
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids->contains(q[i]);
  return hits;
}

// Stored in a global, and changed through it by a call given nothing. Tessera
// can't see this, and rewrites: the encapsulation assumption -- an object
// changes only through calls given it or one of its holders -- rules such a
// library out. This case records that the assumption, not the analysis, is
// what excludes it.
void register_globally(Vec &v);
void touch_registered();
// CHECK-LABEL: define {{.*}}@global_registry(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int global_registry(const int *q, int nq) {
  Vec ids(q, nq);
  register_globally(ids);
  ids.deduplicate();
  touch_registered();
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}
