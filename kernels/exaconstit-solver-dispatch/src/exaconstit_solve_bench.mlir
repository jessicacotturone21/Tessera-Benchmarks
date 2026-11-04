// Solver dispatch under a symmetry guard.
//
//   if symmetric(C), exa.solve(C, b, x, n, m, t) -> exa.solve_cg(C, b, x, n, m, t)
//
// exa.solve is GMRES(30), correct for any nonsingular operator. exa.solve_cg is
// CG, which requires a symmetric positive definite one. ExaConstit DEFAULTS TO
// CG (src/options/option_parser_v2.hpp:592) with nothing checking the symmetry
// it needs; this makes that dispatch checked instead of assumed.
//
// Unlike the element-kernel benchmark (exaconstit_btcb_bench.mlir), this is a
// plain single-call conditional rewrite: no chain, no change of data
// representation, so it steps around all three defects that blocked that one.
//
// Only C carries tessera.layout -- it is the predicate's operand and must point
// at 36 contiguous doubles. b, x and the scalars need nothing.
//
// Arms are the same file through different pipelines; see
// build_exaconstit_solve.sh.

module {
  llvm.func @exa_solve_setup(i32, !llvm.ptr) -> !llvm.ptr
  llvm.func @exa_solve_pa_ptr(!llvm.ptr) -> !llvm.ptr
  llvm.func @exa_solve_maxit(!llvm.ptr) -> i64
  llvm.func @exa_solve_reps(!llvm.ptr) -> i64
  llvm.func @exa_solve_tol(!llvm.ptr) -> f64
  llvm.func @exa_solve_c_ptr(!llvm.ptr) -> !llvm.ptr
  llvm.func @exa_solve_b_ptr(!llvm.ptr) -> !llvm.ptr
  llvm.func @exa_solve_x_ptr(!llvm.ptr) -> !llvm.ptr
  llvm.func @exa_solve_now() -> f64
  llvm.func @exa_solve_report(!llvm.ptr, f64, f64)

  tessera.define private @exa.solve(
      !llvm.ptr {tessera.layout = {elem = f64, rows = 6 : i64, cols = 6 : i64,
                                   row_major = true}},
      !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f64) -> f64
    attributes {argModes = [unit, unit, unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_solve"}

  tessera.define private @exa.solve_cg(
      !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f64) -> f64
    attributes {argModes = [unit, unit, unit, unit, unit, unit], pure = false,
                tessera.original_name = "exa_solve_cg"}

  tessera.optimizations {
    tessera.optimization
      "if symmetric(C), exa.solve(C, b, x, n, m, t) -> exa.solve_cg(C, b, x, n, m, t)"
  }

  // `reps` solves; returns the last iteration count. The guard sits inside the
  // loop, so the check runs once per solve -- which is already generous to the
  // base arm, since a real code would check once per Newton step and amortize
  // over many more iterations than this.
  llvm.func @exa_run(%ds: !llvm.ptr) -> f64 {
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %z = llvm.mlir.constant(0.000000e+00 : f64) : f64
    %reps = llvm.call @exa_solve_reps(%ds) : (!llvm.ptr) -> i64
    %C = llvm.call @exa_solve_c_ptr(%ds) : (!llvm.ptr) -> !llvm.ptr
    %b = llvm.call @exa_solve_b_ptr(%ds) : (!llvm.ptr) -> !llvm.ptr
    %x = llvm.call @exa_solve_x_ptr(%ds) : (!llvm.ptr) -> !llvm.ptr
    %n = llvm.call @exa_solve_pa_ptr(%ds) : (!llvm.ptr) -> !llvm.ptr
    %m = llvm.call @exa_solve_maxit(%ds) : (!llvm.ptr) -> i64
    %t = llvm.call @exa_solve_tol(%ds) : (!llvm.ptr) -> f64
    llvm.br ^head(%c0, %z : i64, f64)
  ^head(%i: i64, %last: f64):
    %more = llvm.icmp "slt" %i, %reps : i64
    llvm.cond_br %more, ^body, ^exit(%last : f64)
  ^body:
    %r = tessera.call @exa.solve(%C, %b, %x, %n, %m, %t)
         : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, f64) -> f64
    %i2 = llvm.add %i, %c1 : i64
    llvm.br ^head(%i2, %r : i64, f64)
  ^exit(%out: f64):
    llvm.return %out : f64
  }

  llvm.func @main(%argc: i32, %argv: !llvm.ptr) -> i32 {
    %ok = llvm.mlir.constant(0 : i32) : i32
    %ds = llvm.call @exa_solve_setup(%argc, %argv) : (i32, !llvm.ptr) -> !llvm.ptr
    %warm = llvm.call @exa_run(%ds) : (!llvm.ptr) -> f64
    %t0 = llvm.call @exa_solve_now() : () -> f64
    %its = llvm.call @exa_run(%ds) : (!llvm.ptr) -> f64
    %t1 = llvm.call @exa_solve_now() : () -> f64
    %dt = llvm.fsub %t1, %t0 : f64
    llvm.call @exa_solve_report(%ds, %dt, %its) : (!llvm.ptr, f64, f64) -> ()
    llvm.return %ok : i32
  }
}
