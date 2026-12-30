#ifndef CORRECTIONLIB_CORRECTION_JIT_H
#define CORRECTIONLIB_CORRECTION_JIT_H
// Optional JIT-compiled evaluation of Formula expressions.
//
// The stock FormulaAst::evaluate() walks the parsed expression tree on every
// call (a switch + std::variant extraction per node). For the handful of distinct
// expressions that a CorrectionSet actually contains, that tree can instead be
// translated once into a small native function and executed directly. This
// header is ROOT-free; the cling-based implementation lives in formula_jit.cc
// and is only compiled when correctionlib is built with ROOT *and* the
// CORRECTIONLIB_ENABLE_ROOT_JIT CMake switch is on. Otherwise compile() returns
// a null function pointer and callers fall back to the AST evaluator.
#include <cstddef>
#include <string>
#include <vector>

namespace correction {

  struct FormulaAst;

  namespace jit {
    // A compiled formula: reads its free variables from v[] (in the slot order
    // recorded in Result::vars) and, for generic formulas, its parameters from p[].
    using Fn = double (*)(const double *, const double *);

    // Hard cap on the number of distinct free variables a compiled formula may
    // reference; formulas above this are left to the AST evaluator.
    inline constexpr std::size_t kJitMaxVars = 32;

    struct Result {
      Fn fn{nullptr};                 // nullptr -> JIT unavailable, use the AST
      std::vector<std::size_t> vars;  // slot -> absolute input index of values[]
    };

    // Translate the AST to native code, reusing a globally cached, reader/writer
    // locked map from generated source to function pointer. The first call for a
    // given expression compiles it (writer lock on insert); later calls with the
    // same generated source just fetch the pointer (reader lock).
    Result compile(const FormulaAst &ast);

    // The generated C expression body for an AST (this is the cache key), and the
    // slot -> absolute-input-index map it expects in v[]. Parameters are emitted
    // as p[index] so the body only depends on the expression, not on a particular
    // parametrisation; pass the matching parameters at evaluation time.
    std::string emitSource(const FormulaAst &ast, std::vector<std::size_t> &vars);

    // True when a ROOT interpreter is available for JIT compilation.
    bool available();
  } // namespace jit
} // namespace correction

#endif
