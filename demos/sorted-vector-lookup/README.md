# Sorted vector: a fact that a mutation must end

```
src/Vec.h   deduplicate() guarantees sorted(this);
            if sorted(this), vec.contains(this, x)  (linear scan)  ->  vec.binary_search(this, x)  (binary search)
```

`Vec` is a toy vector class written for this demo. The program (`src/application.cpp`) has no annotation: it loads a
list, deduplicates it, and looks values up in a loop. The fact comes from `deduplicate()` and reaches `contains()`, which
the rule rewrites.

Other calls keep the fact if the header says so. `get_element()` and `size()` only read the vector, so they are
`tessera_unchanged("this")` (formerly `tessera_keeps` and `tessera_readonly`, both still accepted). `remove_if()`
changes it but keeps it sorted, so it is `tessera_preserves("sorted", "this")`.
`tessera_preserves` keeps a fact on `this` only for a `void` member: on one that returns a value, it says the returned
value has the property, and the call ends the fact on `this`.

| arm | how |
|---|---|
| rcbase | no annotations: linear scan |
| tessera | `-DVEC_ENABLE_TESSERA_ANNOTATIONS` |
| manual | `-DMANUAL_BSEARCH`: `binary_search` by hand |

```
./build.sh                  # prints which contains each arm calls
./run.sh [runs] [n ...]     # default 5 runs, n = 1e3 1e4 1e5 1e6; 2000 lookups each, the deduplicate not timed
./test.sh                   # FileCheck: which lookups the rewrite may and may not touch
./dump_ir.sh [arm] [pass ...]  # the IR after each pass, or around the named passes, in build/ir/<arm>/passes.log
```

## Results

`results/2026-11-01_140842.txt`, pinned to CPU 9 (`CPU=9 ./run.sh`), median ns per lookup, plugin built from Enzyme-JaX
8f7fd6ecd:

| n | linear | tessera | manual | speedup |
|---|---|---|---|---|
| 10³ | 175 | 14 | 14 | 13x |
| 10⁴ | 1705 | 43 | 43 | 40x |
| 10⁵ | 16944 | 60 | 60 | 282x |
| 10⁶ | 167118 | 95 | 90 | 1760x |

Every arm counts the same hits. This is O(n) → O(log n) on a toy library: it shows a property flowing to a call that can
use it, not a speedup to quote.

## Soundness

`tests/rewrites.cpp` also checks soundness: a fact assumed on entry (`tessera_assumes("sorted(ids)")`) must end at
anything that may change the vector. `./test.sh` passes. `push_back_in_assuming_callee` and
`unknown_call_in_assuming_callee` failed with the 2026-10-23 plugin and keep the linear `contains` since Enzyme-JaX
2e4058c9a; `lookups_in_assuming_callee`, where nothing changes the vector, is still rewritten.

`tests/escapes.cpp` checks holders: a call may store a pointer to the vector inside another object (as KSPSetOperators
stores A inside the KSP), and a later call given that object, but not the vector, may change it. Any call, annotated or
not, may store any pointer it is given, unless the parameter is marked with C's `__attribute__((noescape))`, which
counts on any declaration, with or without a tessera annotation; leaving noescape out only loses rewrites. The cases where the vector is changed through a holder must keep the linear
`contains`. One case, `global_registry`, is rewritten on purpose: the vector is stored in a global and changed through
it by a call given nothing, which Tessera can't see. It is ruled out by
the encapsulation assumption (an object changes only through calls given it or one of its holders), and the test records
that the assumption, not the analysis, is what excludes it.

The escape cases were found unsound on 2026-11-03 with the plugin from Enzyme-JaX 8f7fd6ecd, which rewrote all three.
