// ExaConstit B^T C B -- the first benchmark to exercise a tessera CONDITIONAL
// rewrite end to end.
//
// WHY A HAND-WRITTEN .mlir AND NOT A .cpp
//
// reactant-clang is built from a pinned upstream Enzyme-JAX tarball
// (OVERRIDE_ENZYMEXLA_PATH = "" in Reactant/enzyme/workspace.bzl), whose
// pipeline predates tessera-lower-guards. Going through C++ would mean a local
// override plus a full toolchain rebuild. Worse, there is currently NO
// source-level syntax for tessera.layout: the annotation grammar in
// LLVMToTessera.cpp accepts only `arg:val=in|out|inout`. Writing the fixture in
// MLIR sidesteps both -- the layout dict can simply be stated.
//
// WHAT IS MEASURED
//
//   if symmetric(C), exa.btcb(B, C, K, n) -> exa.btcb_sym(B, C, K, n)
//
// modelling ExaNLFIntegrator::AssembleElementGrad (ExaConstit
// src/fem_operators/mechanics_integrators.cpp:90-150). The 6x6 material tangent
// C is symmetric on elastic steps and under associative flow, generally not in
// crystal plasticity. When it is, K = B^T C B is symmetric too and only the
// upper triangle need be computed. Nothing in the IR says so -- the tangent
// comes from an opaque ExaCMech call.
//
// THE TWO ARMS ARE THE SAME FILE THROUGH DIFFERENT PIPELINES
//
//   rewritten:  -parse-optimization-rules -tessera-apply-pdl
//               -tessera-lower-guards -tessera-to-llvm
//   base:       -tessera-to-llvm                  (drops the rules by itself)
//
// so the kernels and the support TU are byte-identical between them and any
// measured difference is the rewrite. See build_exaconstit_bench.sh.
//
// WHY C IS AN UNLIFTED POINTER
//
// resolveMatrixLayout finds the predicate's argument by scanning the guard's
// else-region call for the operand value (Predicates.cpp:88-101), so liftedness
// is irrelevant to it -- and emitElement GEPs the operand directly with f64
// (Predicates.cpp:341-354), so it must point at 36 contiguous doubles. Lifting
// K (an n x n output) would additionally make tessera-to-llvm alloca-and-copy it
// at every call, a pure measurement artifact. All four operands stay `unit`.
//
// Only C carries tessera.layout. B is 24x6 (non-square) and K is n x n, but
// neither is a predicate argument, so neither needs one -- verified: no
// diagnostic and no inference remark.

module {
  //===--------------------------------------------------------------------===//
  // Support, implemented in exaconstit_btcb_support.c
  //===--------------------------------------------------------------------===//
  llvm.func @exa_setup(i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @exa_num_sites(!llvm.ptr) -> i64
  llvm.func @exa_n(!llvm.ptr) -> i64
  llvm.func @exa_bt_ptr(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @exa_c_ptr(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @exa_k_ptr(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @exa_perturb(!llvm.ptr, i64)
  llvm.func @exa_now_seconds() -> f64
  llvm.func @exa_report(!llvm.ptr, f64, i64, f64)

  //===--------------------------------------------------------------------===//
  // The two arms of the rewrite, implemented in exaconstit_btcb_kernels.c
  //
  // Bodyless, so tessera-to-llvm emits real extern declarations and the C
  // definitions are what link. `private` is mandatory: a public symbol
  // declaration is rejected, and spelling sym_visibility in the attribute dict
  // is rejected as an inferred attribute.
  //===--------------------------------------------------------------------===//
  tessera.define private @exa.btcb(
      !llvm.ptr,
      !llvm.ptr {tessera.layout = {elem = f64, rows = 6 : i64, cols = 6 : i64,
                                   row_major = true}},
      !llvm.ptr,
      i64) -> f64
    attributes {argModes = [unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_btcb"}

  tessera.define private @exa.btcb_sym(
      !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> f64
    attributes {argModes = [unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_btcb_sym"}

  tessera.optimizations {
    tessera.optimization
      "if symmetric(C), exa.btcb(B, C, K, n) -> exa.btcb_sym(B, C, K, n)"
  }

  //===--------------------------------------------------------------------===//
  // The timed sweep. The guard lands inside this loop, once per site.
  //
  // Each site has its own C, reached through an opaque call, so the check
  // cannot be hoisted out of the loop -- it genuinely runs per site. Returns
  // the summed trace as a cheap running checksum; the discriminating full-K
  // checksum is computed in exa_report, outside the timed region.
  //===--------------------------------------------------------------------===//
  llvm.func @exa_sweep(%ds: !llvm.ptr) -> f64 {
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %zero = llvm.mlir.constant(0.000000e+00 : f64) : f64
    %sites = llvm.call @exa_num_sites(%ds) : (!llvm.ptr) -> i64
    %n = llvm.call @exa_n(%ds) : (!llvm.ptr) -> i64
    llvm.br ^head(%c0, %zero : i64, f64)
  ^head(%i: i64, %acc: f64):
    %more = llvm.icmp "slt" %i, %sites : i64
    llvm.cond_br %more, ^body, ^exit(%acc : f64)
  ^body:
    llvm.call @exa_perturb(%ds, %i) : (!llvm.ptr, i64) -> ()
    %B = llvm.call @exa_bt_ptr(%ds, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %C = llvm.call @exa_c_ptr(%ds, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %K = llvm.call @exa_k_ptr(%ds, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = tessera.call @exa.btcb(%B, %C, %K, %n)
         : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> f64
    %acc2 = llvm.fadd %acc, %r : f64
    %i2 = llvm.add %i, %c1 : i64
    llvm.br ^head(%i2, %acc2 : i64, f64)
  ^exit(%out: f64):
    llvm.return %out : f64
  }

  //===--------------------------------------------------------------------===//
  // One untimed warm pass so neither arm pays first-touch page faults, then one
  // timed pass. Both arms do exactly this.
  //===--------------------------------------------------------------------===//
  llvm.func @main(%argc: i32, %argv: !llvm.ptr) -> i32 {
    %ok = llvm.mlir.constant(0 : i32) : i32
    %ds = llvm.call @exa_setup(%argc, %argv) : (i32, !llvm.ptr) -> !llvm.ptr
    %warm = llvm.call @exa_sweep(%ds) : (!llvm.ptr) -> f64
    %t0 = llvm.call @exa_now_seconds() : () -> f64
    %sum = llvm.call @exa_sweep(%ds) : (!llvm.ptr) -> f64
    %t1 = llvm.call @exa_now_seconds() : () -> f64
    %dt = llvm.fsub %t1, %t0 : f64
    %iters = llvm.call @exa_num_sites(%ds) : (!llvm.ptr) -> i64
    %chk = llvm.fadd %sum, %warm : f64
    llvm.call @exa_report(%ds, %dt, %iters, %chk)
      : (!llvm.ptr, f64, i64, f64) -> ()
    llvm.return %ok : i32
  }
}
