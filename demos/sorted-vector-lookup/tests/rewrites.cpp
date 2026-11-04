// Which lookups Tessera turns into binary searches, through the whole
// reactant-clang pipeline. Run by ../test.sh, which compiles this file
// to LLVM IR twice and checks each with FileCheck:
//
//   -DVEC_ENABLE_TESSERA_ANNOTATIONS   --check-prefix=CHECK
//   (no annotations)                      --check-prefix=NOANNOT
//
// Every case calls contains() on a vector; the checks say whether the call
// left in the IR is contains() or binary_search().

#include "Vec.h"

bool is_expired(int id);
// Defined elsewhere, so Tessera can't see what they do to the vector.
void log_ids(Vec &ids);
void touch_escaped();
Vec *escaped;

// Without annotations, nothing is rewritten.
// NOANNOT-NOT: call {{.*}}@_ZN3Vec13binary_searchEi

// Deduplicated, so sorted, then only looked up in: rewritten, in the loop.
// CHECK-LABEL: define {{.*}}@deduplicate_then_lookups(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int deduplicate_then_lookups(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// remove_if changes the vector but keeps it sorted.
// CHECK-LABEL: define {{.*}}@remove_if_keeps_sorted(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int remove_if_keeps_sorted(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  ids.remove_if(is_expired);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// size() and get_element() only read it, in the loop or before it.
// CHECK-LABEL: define {{.*}}@reads_between(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int reads_between(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  int hits = ids.get_element(0);
  for (long i = 0; i < ids.size(); i++)
    hits += ids.contains(q[i]);
  return hits;
}

// The lookups are in another function, inlined before Tessera runs.
static int count_hits(Vec &ids, const int *q, int nq) {
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}
// CHECK-LABEL: define {{.*}}@lookups_in_helper(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int lookups_in_helper(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  return count_hits(ids, q, nq);
}

// Never sorted.
// CHECK-LABEL: define {{.*}}@never_sorted(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int never_sorted(const int *q, int nq) {
  Vec ids(q, nq);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// push_back may break sortedness.
// CHECK-LABEL: define {{.*}}@push_back_between(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int push_back_between(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  ids.push_back(-1);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// So may set.
// CHECK-LABEL: define {{.*}}@set_between(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int set_between(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  ids.set(0, 1 << 30);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// And so may a function the header says nothing about.
// CHECK-LABEL: define {{.*}}@unannotated_call_between(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int unannotated_call_between(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  log_ids(ids);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// A push_back in the loop breaks it for the next iteration's lookup.
// CHECK-LABEL: define {{.*}}@push_back_in_loop(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int push_back_in_loop(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  int hits = 0;
  for (int i = 0; i < nq; i++) {
    hits += ids.contains(q[i]);
    ids.push_back(q[i]);
  }
  return hits;
}

// Sorted on one path only.
// CHECK-LABEL: define {{.*}}@sorted_on_one_branch(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int sorted_on_one_branch(const int *q, int nq, bool dedup) {
  Vec ids(q, nq);
  if (dedup)
    ids.deduplicate();
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Its address escapes, so a call that isn't given it might still change it.
// CHECK-LABEL: define {{.*}}@address_escapes(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int address_escapes(const int *q, int nq) {
  Vec ids(q, nq);
  ids.deduplicate();
  escaped = &ids;
  touch_escaped();
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Sorted by a helper that isn't inlined. Unless the helper says so, its call
// might have left the vector any way at all.
__attribute__((noinline)) void dedup_ids(Vec &ids) { ids.deduplicate(); }
// CHECK-LABEL: define {{.*}}@sorted_by_unannotated_helper(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" int sorted_by_unannotated_helper(const int *q, int nq) {
  Vec ids(q, nq);
  dedup_ids(ids);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Once it says so, every caller benefits.
VEC_ANNOTATE(tessera_guarantees("sorted(ids)"))
__attribute__((noinline)) void dedup_ids_guaranteed(Vec &ids) { ids.deduplicate(); }
// CHECK-LABEL: define {{.*}}@sorted_by_guaranteeing_helper(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int sorted_by_guaranteeing_helper(const int *q, int nq) {
  Vec ids(q, nq);
  dedup_ids_guaranteed(ids);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// A function given the vector knows only what it states about it.
// CHECK-LABEL: define {{.*}}@lookups_in_plain_callee(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" __attribute__((noinline)) int
lookups_in_plain_callee(Vec &ids, const int *q, int nq) {
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// Assuming it sorted on entry.
// CHECK-LABEL: define {{.*}}@lookups_in_assuming_callee(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" VEC_ANNOTATE(tessera_assumes("sorted(ids)"))
__attribute__((noinline)) int
lookups_in_assuming_callee(Vec &ids, const int *q, int nq) {
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// The assumption is of the vector on entry: a push_back in the callee ends it.
// CHECK-LABEL: define {{.*}}@push_back_in_assuming_callee(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" VEC_ANNOTATE(tessera_assumes("sorted(ids)"))
__attribute__((noinline)) int
push_back_in_assuming_callee(Vec &ids, const int *q, int nq) {
  ids.push_back(-1);
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// So does a call the callee can't see into: the caller may have kept a
// pointer to the vector somewhere that call can reach.
// CHECK-LABEL: define {{.*}}@unknown_call_in_assuming_callee(
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK: call {{.*}}@_ZN3Vec8containsEi
// CHECK-NOT: call {{.*}}@_ZN3Vec13binary_searchEi
extern "C" VEC_ANNOTATE(tessera_assumes("sorted(ids)"))
__attribute__((noinline)) int
unknown_call_in_assuming_callee(Vec &ids, const int *q, int nq) {
  touch_escaped();
  int hits = 0;
  for (int i = 0; i < nq; i++)
    hits += ids.contains(q[i]);
  return hits;
}

// The program as the paper shows it: the list comes from elsewhere, and the
// queries are another vector.
Vec load_ids();
// CHECK-LABEL: define {{.*}}@process(
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
// CHECK: call {{.*}}@_ZN3Vec13binary_searchEi
// CHECK-NOT: call {{.*}}@_ZN3Vec8containsEi
extern "C" int process(const Vec &queries) {
  Vec ids = load_ids();
  ids.deduplicate();
  int hits = 0;
  for (int q : queries)
    if (ids.contains(q))
      hits++;
  return hits;
}
