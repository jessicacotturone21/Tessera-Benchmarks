// A'' de-risk: a CHAIN rewrite whose predicate names a variable appearing only
// in the NESTED (producer) call, not in the root (consumer) call.
//
// This is the part most likely to break: resolveMatrixLayout locates the
// predicate's argument by scanning the call in the guard's ELSE region
// (Predicates.cpp:88-101, findOriginalCall), and for a chain the root is
// exa.assemble -- which does not take C. If only the root is cloned into the
// else region, C is not among its operands and the layout cannot be resolved.

module {
  tessera.define private @exa.btcb(
      !llvm.ptr,
      !llvm.ptr {tessera.layout = {elem = f64, rows = 6 : i64, cols = 6 : i64,
                                   row_major = true}},
      !llvm.ptr, i64) -> !llvm.ptr
    attributes {argModes = [unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_btcb"}

  tessera.define private @exa.btcb_packed(
      !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    attributes {argModes = [unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_btcb_packed"}

  tessera.define private @exa.assemble(!llvm.ptr, !llvm.ptr {tessera.layout = {elem = f64, rows = 6 : i64, cols = 6 : i64, row_major = true}}, !llvm.ptr, i64) -> f64
    attributes {argModes = [unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_assemble"}

  tessera.define private @exa.assemble_packed(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> f64
    attributes {argModes = [unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_assemble_packed"}

  tessera.optimizations {
    tessera.optimization
      "if symmetric(C), exa.assemble(exa.btcb(B, C, K, n), C, G, n) -> exa.assemble_packed(exa.btcb_packed(B, C, K, n), C, G, n)"
  }

  llvm.func @site(%B: !llvm.ptr, %C: !llvm.ptr, %K: !llvm.ptr,
                  %G: !llvm.ptr, %n: i64) -> f64 {
    %0 = tessera.call @exa.btcb(%B, %C, %K, %n)
         : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %1 = tessera.call @exa.assemble(%0, %C, %G, %n)
         : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> f64
    llvm.return %1 : f64
  }
}
