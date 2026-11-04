// Fallback implementations for tessera replacement ops, compiled so that no
// MFEM function is annotated and therefore nothing here can be rewritten.
//
// WHY THIS FILE EXISTS
//
// A replacement op needs a fallback for inputs its fast path cannot handle,
// and the natural fallback -- calling the function the rule replaces -- is
// exactly the pattern that rule matches. The rewrite is applied greedily over
// the whole module with no exclusion for the body of the op it rewrites onto,
// so written naively the fallback becomes a call to its own caller and recurses
// until the stack dies, on precisely the inputs the guard exists to protect.
//
// Everything defined here is the escape hatch: a thin wrapper that calls the
// original function from a translation unit where that function carries no
// annotation, so there is nothing for any rule to match. Callers reach it
// through tessera_wrappers.hpp, whose declarations carry no annotations either.
//
// THE #undef BELOW IS LOAD-BEARING -- DO NOT REMOVE IT
//
// What matters is the macro state at the moment densemat.hpp is parsed. These
// two lines run before any include, so this file is annotation-free even when
// the build passes -DMFEM_ENABLE_TESSERA_ANNOTATIONS, which it does in the
// annotated arm. That is deliberate: it makes the guarantee a property of this
// file rather than of a compile line someone has to remember, and adding the
// define later cannot silently re-arm the recursion.
//
// The one requirement is that nothing include densemat.hpp before these lines.
// Keep the #undefs first, and keep this file small enough that staying that way
// is obvious.
//
// Verified: compiling this TU with -DMFEM_ENABLE_TESSERA_ANNOTATIONS
// -DTESSERA_ENABLE_ANNOTATIONS still emits a direct
// `call @_ZN4mfem11DenseMatrix6InvertEv` -- unlifted and unrewritten.
#undef MFEM_ENABLE_TESSERA_ANNOTATIONS
#undef TESSERA_ENABLE_ANNOTATIONS

// Only densemat.hpp, not the umbrella mfem.hpp, which pulls in general/zstr.hpp
// and cannot be compiled with -fno-exceptions.
#include "linalg/densemat.hpp"

#include "tessera_wrappers.hpp"

void InvertNoRewrite(mfem::DenseMatrix &a)
{
   a.Invert();
}

void MultNoRewrite(const mfem::DenseMatrix &b, const mfem::DenseMatrix &c,
                   mfem::DenseMatrix &a)
{
   mfem::Mult(b, c, a);
}

void MultAtBNoRewrite(const mfem::DenseMatrix &A, const mfem::DenseMatrix &B,
                      mfem::DenseMatrix &AtB)
{
   mfem::MultAtB(A, B, AtB);
}
