// Optional cling-backed JIT for correctionlib Formula expressions.
//
// This translation unit is always compiled, but the ROOT interpreter is only
// used (and its headers only included) when CORRECTIONLIB_WITH_ROOT_JIT is
// defined, i.e. when correctionlib is built against ROOT *and* the
// CORRECTIONLIB_ENABLE_ROOT_JIT CMake switch is on. With the switch off, or
// without ROOT, compile() returns a null function pointer and callers fall back
// to the stock AST evaluator.
#include "correction_jit.h"
#include "correction.h"

#include <cstddef>
#include <string>
#include <vector>

#ifdef CORRECTIONLIB_WITH_ROOT_JIT
#include <TInterpreter.h>
#include <TROOT.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#endif

namespace correction {
  namespace jit {

#ifndef CORRECTIONLIB_WITH_ROOT_JIT

    Result compile(const FormulaAst &) { return {}; }
    bool available() { return false; }

#else // CORRECTIONLIB_WITH_ROOT_JIT

    namespace {
      // Walk the FormulaAst and produce the C expression it computes. The emitted
      // expression mirrors FormulaAst::evaluate() node-for-node (same operations,
      // same left/right order) so the result is bit-identical. Free variables are
      // emitted as v[slot], generic-formula parameters as p[index].
      struct Emitter {
        std::vector<std::size_t> &vars;                       // slot -> absolute input index
        std::unordered_map<std::size_t, std::size_t> slotOf;  // absolute index -> slot

        explicit Emitter(std::vector<std::size_t> &v) : vars(v) {}

        std::size_t slotFor(std::size_t absIdx) {
          auto it = slotOf.find(absIdx);
          if (it != slotOf.end()) return it->second;
          std::size_t s = vars.size();
          vars.push_back(absIdx);
          slotOf.emplace(absIdx, s);
          return s;
        }

        static std::string num(double d) {
          char b[64];
          std::snprintf(b, sizeof b, "%.17g", d);
          std::string s(b);
          // force a double literal so e.g. std::max(x, 0) deduces std::max<double>
          if (s.find_first_of(".eEnN") == std::string::npos) s += ".0";
          return s;
        }

        std::string emit(const FormulaAst &n) {
          using NT = FormulaAst::NodeType;
          const auto &d = n.data();
          switch (n.nodetype()) {
            case NT::Literal:
              return "(" + num(std::get<double>(d)) + ")";
            case NT::Variable:
              return "(v[" + std::to_string(slotFor(std::get<std::size_t>(d))) + "])";
            case NT::Parameter:
              return "(p[" + std::to_string(std::get<std::size_t>(d)) + "])";
            case NT::Unary: {
              const auto a = "(" + emit(n.children()[0]) + ")";
              switch (std::get<FormulaAst::UnaryOp>(d)) {
                case FormulaAst::UnaryOp::Negative: return "(-" + a + ")";
                case FormulaAst::UnaryOp::Log:      return "std::log" + a;
                case FormulaAst::UnaryOp::Log10:    return "std::log10" + a;
                case FormulaAst::UnaryOp::Exp:      return "std::exp" + a;
                case FormulaAst::UnaryOp::Erf:      return "std::erf" + a;
                case FormulaAst::UnaryOp::Sqrt:     return "std::sqrt" + a;
                case FormulaAst::UnaryOp::Abs:      return "std::abs" + a;
                case FormulaAst::UnaryOp::Cos:      return "std::cos" + a;
                case FormulaAst::UnaryOp::Sin:      return "std::sin" + a;
                case FormulaAst::UnaryOp::Tan:      return "std::tan" + a;
                case FormulaAst::UnaryOp::Acos:     return "std::acos" + a;
                case FormulaAst::UnaryOp::Asin:     return "std::asin" + a;
                case FormulaAst::UnaryOp::Atan:     return "std::atan" + a;
                case FormulaAst::UnaryOp::Cosh:     return "std::cosh" + a;
                case FormulaAst::UnaryOp::Sinh:     return "std::sinh" + a;
                case FormulaAst::UnaryOp::Tanh:     return "std::tanh" + a;
                case FormulaAst::UnaryOp::Acosh:    return "std::acosh" + a;
                case FormulaAst::UnaryOp::Asinh:    return "std::asinh" + a;
                case FormulaAst::UnaryOp::Atanh:    return "std::atanh" + a;
              }
              throw std::runtime_error("correctionlib JIT: unknown unary operator");
            }
            case NT::Binary: {
              const auto l = "(" + emit(n.children()[0]) + ")";
              const auto r = "(" + emit(n.children()[1]) + ")";
              switch (std::get<FormulaAst::BinaryOp>(d)) {
                // ternaries return 1.0/0.0 exactly as FormulaAst::evaluate does
                case FormulaAst::BinaryOp::LogicalOr:
                  return "(((" + l + ")!=0.0)||((" + r + ")!=0.0))?1.0:0.0";
                case FormulaAst::BinaryOp::LogicalAnd:
                  return "(((" + l + ")!=0.0)&&((" + r + ")!=0.0))?1.0:0.0";
                case FormulaAst::BinaryOp::Equal:    return "(((" + l + ")==(" + r + ")))?1.0:0.0";
                case FormulaAst::BinaryOp::NotEqual:  return "(((" + l + ")!=(" + r + ")))?1.0:0.0";
                case FormulaAst::BinaryOp::Greater:   return "(((" + l + ")>(" + r + ")))?1.0:0.0";
                case FormulaAst::BinaryOp::Less:      return "(((" + l + ")<(" + r + ")))?1.0:0.0";
                case FormulaAst::BinaryOp::GreaterEq: return "(((" + l + ")>=(" + r + ")))?1.0:0.0";
                case FormulaAst::BinaryOp::LessEq:    return "(((" + l + ")<=(" + r + ")))?1.0:0.0";
                case FormulaAst::BinaryOp::Minus: return "((" + l + ")-(" + r + "))";
                case FormulaAst::BinaryOp::Plus:  return "((" + l + ")+(" + r + "))";
                case FormulaAst::BinaryOp::Div:   return "((" + l + ")/(" + r + "))";
                case FormulaAst::BinaryOp::Times: return "((" + l + ")*(" + r + "))";
                case FormulaAst::BinaryOp::Pow:   return "std::pow(" + l + "," + r + ")";
                case FormulaAst::BinaryOp::Atan2: return "std::atan2(" + l + "," + r + ")";
                case FormulaAst::BinaryOp::Max:   return "std::max(" + l + "," + r + ")";
                case FormulaAst::BinaryOp::Min:   return "std::min(" + l + "," + r + ")";
              }
              throw std::runtime_error("correctionlib JIT: unknown binary operator");
            }
          }
          throw std::runtime_error("correctionlib JIT: unknown formula node");
        }
      };

      // Global cache: generated C source -> compiled function pointer.
      // Reads (lookups) take the shared lock; inserts take the exclusive lock.
      struct JitCache {
        std::shared_mutex mutex;
        std::unordered_map<std::string, Fn> map;
      };
      JitCache g_cache;
      std::atomic<unsigned> g_counter{0u};
    } // anonymous namespace

    bool available() {
      return gInterpreter != nullptr;
    }

    Result compile(const FormulaAst &ast) {
      Result res;
      Emitter em{res.vars};
      const std::string body = em.emit(ast);
      if (res.vars.size() > kJitMaxVars) {
        res.vars.clear();
        return res; // too many inputs for the fixed-size JIT calling convention
      }

      // 1) reader lock: is this exact expression already compiled?
      {
        std::shared_lock<std::shared_mutex> read(g_cache.mutex);
        auto it = g_cache.map.find(body);
        if (it != g_cache.map.end()) {
          res.fn = it->second;
          return res;
        }
      }

      // 2) miss: compile outside the lock, then insert under the writer lock.
      if (!available()) {
        res.vars.clear();
        return res;
      }
      const std::string name = "correctionlib_jit_fn_" + std::to_string(g_counter++);
      const std::string src =
          "#include <cmath>\n#include <algorithm>\n"
          "extern \"C\" double " + name +
          "(const double* v, const double* p){ (void)v; (void)p; return " + body + "; }\n";
      if (!gInterpreter->Declare(src.c_str())) {
        res.vars.clear();
        return res;
      }
      const long addr = (long)gInterpreter->ProcessLine(("(long)&" + name).c_str());
      Fn fn = nullptr;
      {
        void *vp = reinterpret_cast<void *>(static_cast<std::uintptr_t>(addr));
        std::memcpy(&fn, &vp, sizeof fn);
      }
      if (!fn) {
        res.vars.clear();
        return res;
      }
      {
        std::unique_lock<std::shared_mutex> write(g_cache.mutex);
        auto it = g_cache.map.emplace(body, fn).first;
        res.fn = it->second; // use whichever equivalent entry landed first
      }
      return res;
    }

#endif // CORRECTIONLIB_WITH_ROOT_JIT

  } // namespace jit
} // namespace correction
