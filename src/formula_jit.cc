// Optional cling-backed JIT for correctionlib Formula expressions, plus a set of
// pre-compiled "builtin" evaluators for the formulas commonly shipped in the
// CMS JME correction JSONs.
//
// The generated C body of a formula only depends on the *expression* (its
// parameters are referenced as p[index] and filled in at evaluation time), so all
// the parametrisations of one expression share a single native function. The
// known JME expressions are compiled into this library and pre-inserted into the
// global cache below, so those formulas never need the JIT at all -- this works
// even in a build without ROOT. Any other formula is JIT-compiled on demand with
// the ROOT interpreter when CORRECTIONLIB_WITH_ROOT_JIT is defined (i.e. built
// against ROOT *and* with the CORRECTIONLIB_ENABLE_ROOT_JIT CMake switch on);
// otherwise it falls back to the stock AST tree-walk.
#include "correction_jit.h"
#include "correction.h"

#include <cstddef>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef CORRECTIONLIB_WITH_ROOT_JIT
#include <TInterpreter.h>
#include <TROOT.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#endif

namespace correction {
  namespace jit {

    namespace {
      // Walk the FormulaAst and produce the C expression it computes. The emitted
      // expression mirrors FormulaAst::evaluate() node-for-node (same operations,
      // same left/right order) so the result is bit-identical. Free variables are
      // emitted as v[slot], formula parameters as p[index].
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

      // Global cache: generated C body -> evaluator. Reads take the shared lock,
      // inserts take the exclusive lock. The known JME builtins are pre-inserted
      // below; on-demand JIT results are inserted too.
      struct JitCache {
        std::shared_mutex mutex;
        std::unordered_map<std::string, Fn> map;
      };
      JitCache g_cache;

#ifdef CORRECTIONLIB_WITH_ROOT_JIT
      std::atomic<unsigned> g_counter{0u};
#endif
    } // anonymous namespace

    std::string emitSource(const FormulaAst &ast, std::vector<std::size_t> &vars) {
      Emitter em{vars};
      return em.emit(ast);
    }

    // ======================= generated JME builtins ========================
    // Compiled evaluators for every distinct formula expression used by the JME
    // corrections loaded by examples/run_SFs_DY.py across all eras. Each reads
    // its free variables from v[] and its parameters from p[], matching the
    // generated source exactly (that string is the cache key). Regenerate the
    // block below with the gen_builtins generator if the upstream JSON
    // expressions change.
    // ======================================================================

    namespace {
      struct BuiltinEntry {
        const char *body;  // must match jit::emitSource output exactly
        Fn fn;
      };
// GENERATED by gen_builtins -- do not edit by hand.
// 21 distinct formula bodies (params via p[], vars via v[]).

extern "C" double correctionlib_jit_builtin_0(const double* v, const double* p){ (void)v; (void)p; return (1.0); }
extern "C" double correctionlib_jit_builtin_1(const double* v, const double* p){ (void)v; (void)p; return ((((1.0)))+((((((((((((v[0])))-(((1.0))))))*((((((v[1])))-(((v[2])))))))))/(((v[1]))))))); }
extern "C" double correctionlib_jit_builtin_2(const double* v, const double* p){ (void)v; (void)p; return ((((1.0)))+((((((((std::sqrt(std::max(((((((((v[0])))*(((v[0]))))))-(((1.0))))),((0.0))))))*(((v[1]))))))*(((v[2]))))))); }
extern "C" double correctionlib_jit_builtin_3(const double* v, const double* p){ (void)v; (void)p; return ((((((((((1.0)))/(((((((((p[2])))+((((((p[3])))*((std::log10(((((0.01)))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))+((((((p[4])))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((10.0)))))))))))))))*(((1.0))))))/((((((((((((((((((p[5])))+((((((p[6])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[7])))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[8])))*(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[9]))))),((p[10])))))-(((1.0)))))))))/(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[9]))))),((p[10])))))+(((1.0))))))))))))+((((((p[11])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.30509999999999998)))))))))))+((((((p[12])))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))); }
extern "C" double correctionlib_jit_builtin_4(const double* v, const double* p){ (void)v; (void)p; return ((((1.0)))/(((((((((((((((((((((p[2])))+((((((p[3])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[4])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.29999999999999999)))))))))))+((((((p[5])))*((std::log(((((0.01)))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))+((((((p[6])))*((std::pow((std::log(((((0.01)))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))),((2.0)))))))))))+((((((p[7])))/((std::pow((((((0.10000000000000001)))*((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))),((2.0)))))))))))+((((((p[8])))*((((((1.0)))-((std::erf(((((((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-((std::log((((((((1.0)))+(((p[9]))))))*(((45.0))))))))))/((std::log((((((((1.0)))+(((p[10]))))))*(((1.6699999999999999))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_5(const double* v, const double* p){ (void)v; (void)p; return (p[0]); }
extern "C" double correctionlib_jit_builtin_6(const double* v, const double* p){ (void)v; (void)p; return (((((((p[0])))*((std::max((std::min(((v[0])),((p[3])))),((p[2]))))))))+(((p[1])))); }
extern "C" double correctionlib_jit_builtin_7(const double* v, const double* p){ (void)v; (void)p; return (p[2]); }
extern "C" double correctionlib_jit_builtin_8(const double* v, const double* p){ (void)v; (void)p; return ((((p[4])))*((((((((((((p[5])))*((((((p[6])))+((((((p[7])))*((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))))*(((1.0))))))/(((((((((p[8])))+((((((((((((p[9])))*(((100.0))))))/(((3.0))))))*(((((std::max(((0.0)),(((((1.03091)))-((((((0.051153999999999998)))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.154227)))))))))))))-((std::max(((0.0)),(((((1.03091)))-((((((0.051153999999999998)))*((std::pow(((208.0)),((-0.154227))))))))))))))))))))))+((((((p[10])))*((((((0.0086599999999999993)))-(((((((((0.35008)))+(((((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))*((((((0.55356000000000005)))-((((((0.052769999999999997)))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_9(const double* v, const double* p){ (void)v; (void)p; return ((((p[4])))*((((((((((((p[5])))*((((((p[6])))+((((((p[7])))*((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))))*(((1.0))))))/(((((((((((((((p[8])))+((((((p[9])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[10])))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[11])))*(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[12]))))),((p[13])))))-(((1.0)))))))))/(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[12]))))),((p[13])))))+(((1.0))))))))))))+((((((p[14])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.30509999999999998))))))))))))))); }
extern "C" double correctionlib_jit_builtin_10(const double* v, const double* p){ (void)v; (void)p; return ((((((((((p[4])))*((((((p[5])))*(((((((((p[6])))+(((((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))*((((((p[7])))+(((((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))*(((p[8])))))))))))))))+((((((p[9])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))*(((1.0))))))/((((((((((((((((((p[10])))+((((((p[11])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[12])))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[13])))*(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[14]))))),((p[15])))))-(((1.0)))))))))/(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[14]))))),((p[15])))))+(((1.0))))))))))))+((((((p[16])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.30509999999999998)))))))))))+((((((p[17])))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))); }
extern "C" double correctionlib_jit_builtin_11(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))<(((10.0)))))?1.0:0.0))*(((p[11]))))))+(((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))>=(((10.0)))))?1.0:0.0))*((((((((((((p[2])))+((((((p[3])))/(((((std::pow((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))),((2.0)))))+(((p[4]))))))))))))+((((((p[5])))*((std::exp((-(((((p[6])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7])))))))))))))))))))))+((((((p[8])))*((std::exp((-(((((p[9])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10]))))))))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_12(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))<(((p[12])))))?1.0:0.0))*(((p[11]))))))+(((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))>=(((p[12])))))?1.0:0.0))*((((((((((((p[2])))+((((((p[3])))/(((((std::pow((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))),((2.0)))))+(((p[4]))))))))))))+((((((p[5])))*((std::exp((-(((((p[6])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7])))))))))))))))))))))+((((((p[8])))*((std::exp((-(((((p[9])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10]))))))))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_13(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((1.0)))-((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((((((((p[7])))*(((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))-(((p[6])))))))))*((((((1.0)))+((((((p[8])))*((std::log((((std::max((std::min(((v[1])),((p[3])))),((p[2])))))/(((15.0)))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_14(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((1.0)))-((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((((((((p[7])))*(((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))-(((p[6])))))))))*((std::pow((std::max((std::min(((v[1])),((p[3])))),((p[2])))),((0.0)))))))))))))); }
extern "C" double correctionlib_jit_builtin_15(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((1.0)))-(((((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((p[10]))))))*(((((((((p[7])))*((((((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))/(((p[9]))))))-(((p[6])))))))))*((((((1.0)))+((((((p[8])))*((std::log((((std::max((std::min(((v[1])),((p[3])))),((p[2])))))/(((15.0)))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_16(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((1.0)))-(((((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((p[9]))))))*(((((((((p[7])))*((((((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))/(((p[8]))))))-(((p[6])))))))))*((std::pow((std::max((std::min(((v[1])),((p[3])))),((p[2])))),((0.0)))))))))))))); }
extern "C" double correctionlib_jit_builtin_17(const double* v, const double* p){ (void)v; (void)p; return std::max(((0.0001)),(((((p[2])))+((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))-(((p[3]))))))*((((((p[4])))+((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))-(((p[3]))))))*((((((p[5])))+((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))-(((p[3]))))))*(((p[6]))))))))))))))))))))); }
extern "C" double correctionlib_jit_builtin_18(const double* v, const double* p){ (void)v; (void)p; return std::min((std::sqrt(((((((((((((((((p[2])))*(((p[2]))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[3])))*(((p[3]))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[4])))*(((p[4])))))))))+((std::pow((((((p[5])))/((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))),((4.0)))))))),((1.0))); }
extern "C" double correctionlib_jit_builtin_19(const double* v, const double* p){ (void)v; (void)p; return std::sqrt((((((((((((((p[2])))*((std::abs((p[2])))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[3])))*(((p[3]))))))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((p[5])))))))))))+((((((p[4])))*(((p[4])))))))); }
extern "C" double correctionlib_jit_builtin_20(const double* v, const double* p){ (void)v; (void)p; return (((std::sqrt((((((((((((((p[2])))*((std::abs((p[2])))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[3])))*(((p[3]))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[4])))*(((p[4]))))))))))/((std::sqrt((((((((((((((p[5])))*((std::abs((p[5])))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[6])))*(((p[6]))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[7])))*(((p[7]))))))))))); }

// body -> function, for pre-insertion into the global cache
      constexpr BuiltinEntry g_builtinTable[] = {
        {"(1.0)", &correctionlib_jit_builtin_0},
        {"((((1.0)))+((((((((((((v[0])))-(((1.0))))))*((((((v[1])))-(((v[2])))))))))/(((v[1])))))))", &correctionlib_jit_builtin_1},
        {"((((1.0)))+((((((((std::sqrt(std::max(((((((((v[0])))*(((v[0]))))))-(((1.0))))),((0.0))))))*(((v[1]))))))*(((v[2])))))))", &correctionlib_jit_builtin_2},
        {"((((((((((1.0)))/(((((((((p[2])))+((((((p[3])))*((std::log10(((((0.01)))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))+((((((p[4])))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((10.0)))))))))))))))*(((1.0))))))/((((((((((((((((((p[5])))+((((((p[6])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[7])))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[8])))*(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[9]))))),((p[10])))))-(((1.0)))))))))/(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[9]))))),((p[10])))))+(((1.0))))))))))))+((((((p[11])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.30509999999999998)))))))))))+((((((p[12])))*((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))))", &correctionlib_jit_builtin_3},
        {"((((1.0)))/(((((((((((((((((((((p[2])))+((((((p[3])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[4])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.29999999999999999)))))))))))+((((((p[5])))*((std::log(((((0.01)))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))+((((((p[6])))*((std::pow((std::log(((((0.01)))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))),((2.0)))))))))))+((((((p[7])))/((std::pow((((((0.10000000000000001)))*((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))),((2.0)))))))))))+((((((p[8])))*((((((1.0)))-((std::erf(((((((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-((std::log((((((((1.0)))+(((p[9]))))))*(((45.0))))))))))/((std::log((((((((1.0)))+(((p[10]))))))*(((1.6699999999999999)))))))))))))))))))))", &correctionlib_jit_builtin_4},
        {"(p[0])", &correctionlib_jit_builtin_5},
        {"(((((((p[0])))*((std::max((std::min(((v[0])),((p[3])))),((p[2]))))))))+(((p[1]))))", &correctionlib_jit_builtin_6},
        {"(p[2])", &correctionlib_jit_builtin_7},
        {"((((p[4])))*((((((((((((p[5])))*((((((p[6])))+((((((p[7])))*((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))))*(((1.0))))))/(((((((((p[8])))+((((((((((((p[9])))*(((100.0))))))/(((3.0))))))*(((((std::max(((0.0)),(((((1.03091)))-((((((0.051153999999999998)))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.154227)))))))))))))-((std::max(((0.0)),(((((1.03091)))-((((((0.051153999999999998)))*((std::pow(((208.0)),((-0.154227))))))))))))))))))))))+((((((p[10])))*((((((0.0086599999999999993)))-(((((((((0.35008)))+(((((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))*((((((0.55356000000000005)))-((((((0.052769999999999997)))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))))))", &correctionlib_jit_builtin_8},
        {"((((p[4])))*((((((((((((p[5])))*((((((p[6])))+((((((p[7])))*((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))))*(((1.0))))))/(((((((((((((((p[8])))+((((((p[9])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[10])))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[11])))*(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[12]))))),((p[13])))))-(((1.0)))))))))/(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[12]))))),((p[13])))))+(((1.0))))))))))))+((((((p[14])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.30509999999999998)))))))))))))))", &correctionlib_jit_builtin_9},
        {"((((((((((p[4])))*((((((p[5])))*(((((((((p[6])))+(((((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))*((((((p[7])))+(((((std::log(std::max(((p[2])),(std::min(((p[3])),(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))*(((p[8])))))))))))))))+((((((p[9])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))))))))*(((1.0))))))/((((((((((((((((((p[10])))+((((((p[11])))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[12])))*((std::log(std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[13])))*(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[14]))))),((p[15])))))-(((1.0)))))))))/(((((std::pow(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))/(((p[14]))))),((p[15])))))+(((1.0))))))))))))+((((((p[16])))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((-0.30509999999999998)))))))))))+((((((p[17])))*((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))))))))", &correctionlib_jit_builtin_10},
        {"std::max(((0.0001)),(((((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))<(((10.0)))))?1.0:0.0))*(((p[11]))))))+(((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))>=(((10.0)))))?1.0:0.0))*((((((((((((p[2])))+((((((p[3])))/(((((std::pow((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))),((2.0)))))+(((p[4]))))))))))))+((((((p[5])))*((std::exp((-(((((p[6])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7])))))))))))))))))))))+((((((p[8])))*((std::exp((-(((((p[9])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10])))))))))))))))))))))))))))", &correctionlib_jit_builtin_11},
        {"std::max(((0.0001)),(((((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))<(((p[12])))))?1.0:0.0))*(((p[11]))))))+(((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))>=(((p[12])))))?1.0:0.0))*((((((((((((p[2])))+((((((p[3])))/(((((std::pow((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))),((2.0)))))+(((p[4]))))))))))))+((((((p[5])))*((std::exp((-(((((p[6])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[7])))))))))))))))))))))+((((((p[8])))*((std::exp((-(((((p[9])))*((((((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10]))))))*(((((std::log10(std::max((std::min(((v[0])),((p[1])))),((p[0]))))))-(((p[10])))))))))))))))))))))))))))", &correctionlib_jit_builtin_12},
        {"std::max(((0.0001)),(((((1.0)))-((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((((((((p[7])))*(((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))-(((p[6])))))))))*((((((1.0)))+((((((p[8])))*((std::log((((std::max((std::min(((v[1])),((p[3])))),((p[2])))))/(((15.0))))))))))))))))))))))", &correctionlib_jit_builtin_13},
        {"std::max(((0.0001)),(((((1.0)))-((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((((((((p[7])))*(((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))-(((p[6])))))))))*((std::pow((std::max((std::min(((v[1])),((p[3])))),((p[2])))),((0.0))))))))))))))", &correctionlib_jit_builtin_14},
        {"std::max(((0.0001)),(((((1.0)))-(((((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((p[10]))))))*(((((((((p[7])))*((((((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))/(((p[9]))))))-(((p[6])))))))))*((((((1.0)))+((((((p[8])))*((std::log((((std::max((std::min(((v[1])),((p[3])))),((p[2])))))/(((15.0))))))))))))))))))))))", &correctionlib_jit_builtin_15},
        {"std::max(((0.0001)),(((((1.0)))-(((((((((((std::max((std::min(((v[0])),((p[5])))),((p[4])))))/((std::max((std::min(((v[1])),((p[3])))),((p[2]))))))))*(((p[9]))))))*(((((((((p[7])))*((((((((std::max((std::min(((v[2])),((p[1])))),((p[0])))))/(((p[8]))))))-(((p[6])))))))))*((std::pow((std::max((std::min(((v[1])),((p[3])))),((p[2])))),((0.0))))))))))))))", &correctionlib_jit_builtin_16},
        {"std::max(((0.0001)),(((((p[2])))+((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))-(((p[3]))))))*((((((p[4])))+((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))-(((p[3]))))))*((((((p[5])))+((((((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))-(((p[3]))))))*(((p[6])))))))))))))))))))))", &correctionlib_jit_builtin_17},
        {"std::min((std::sqrt(((((((((((((((((p[2])))*(((p[2]))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[3])))*(((p[3]))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[4])))*(((p[4])))))))))+((std::pow((((((p[5])))/((std::max((std::min(((v[0])),((p[1])))),((p[0]))))))),((4.0)))))))),((1.0)))", &correctionlib_jit_builtin_18},
        {"std::sqrt((((((((((((((p[2])))*((std::abs((p[2])))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[3])))*(((p[3]))))))*((std::pow((std::max((std::min(((v[0])),((p[1])))),((p[0])))),((p[5])))))))))))+((((((p[4])))*(((p[4]))))))))", &correctionlib_jit_builtin_19},
        {"(((std::sqrt((((((((((((((p[2])))*((std::abs((p[2])))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[3])))*(((p[3]))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[4])))*(((p[4]))))))))))/((std::sqrt((((((((((((((p[5])))*((std::abs((p[5])))))))/(((((std::max((std::min(((v[0])),((p[1])))),((p[0])))))*((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+(((((((((p[6])))*(((p[6]))))))/((std::max((std::min(((v[0])),((p[1])))),((p[0])))))))))))+((((((p[7])))*(((p[7])))))))))))", &correctionlib_jit_builtin_20},
        {nullptr, nullptr},
      };
      // Pre-insert the builtins into the global cache at load time.
      struct BuiltinRegistrar {
        BuiltinRegistrar() {
          for (const auto &e : g_builtinTable)
            if (e.body) g_cache.map.emplace(e.body, e.fn);
        }
      };
      BuiltinRegistrar g_builtinRegistrar;
    } // anonymous namespace

    bool available() {
#ifdef CORRECTIONLIB_WITH_ROOT_JIT
      return gInterpreter != nullptr;
#else
      return false;
#endif
    }

    Result compile(const FormulaAst &ast) {
      Result res;
      const std::string body = emitSource(ast, res.vars);
      if (res.vars.size() > kJitMaxVars) {
        res.vars.clear();
        return res; // too many inputs for the fixed-size JIT calling convention
      }

      // 1) reader lock: is this exact body already available (builtin or earlier JIT)?
      {
        std::shared_lock<std::shared_mutex> read(g_cache.mutex);
        auto it = g_cache.map.find(body);
        if (it != g_cache.map.end()) {
          res.fn = it->second;
          return res;
        }
      }

#ifdef CORRECTIONLIB_WITH_ROOT_JIT
      // 2) miss and JIT available: compile outside the lock, insert under the writer lock.
      if (available()) {
        const std::string name = "correctionlib_jit_fn_" + std::to_string(g_counter++);
        const std::string src =
            "#include <cmath>\n#include <algorithm>\n"
            "extern \"C\" double " + name +
            "(const double* v, const double* p){ (void)v; (void)p; return " + body + "; }\n";
        if (gInterpreter->Declare(src.c_str())) {
          const long addr = (long)gInterpreter->ProcessLine(("(long)&" + name).c_str());
          Fn fn = nullptr;
          {
            void *vp = reinterpret_cast<void *>(static_cast<std::uintptr_t>(addr));
            std::memcpy(&fn, &vp, sizeof fn);
          }
          if (fn) {
            std::unique_lock<std::shared_mutex> write(g_cache.mutex);
            auto it = g_cache.map.emplace(body, fn).first;
            res.fn = it->second; // use whichever equivalent entry landed first
            return res;
          }
        }
      }
#endif

      // 3) no compiled code available: fall back to the AST evaluator.
      res.vars.clear();
      return res;
    }

  } // namespace jit
} // namespace correction
