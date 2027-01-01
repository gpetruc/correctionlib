#ifndef CORRECTION_H
#define CORRECTION_H

#include <array>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <variant>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include "correctionlib_version.h"

namespace correction {

constexpr int evaluator_version { 2 };

class JSONObject; // internal wrapper around rapidjson

namespace detail {
  //! Lightweight tagged scalar used to pass positional arguments to the variadic
  //! Correction::evaluate() overload, so that simple lookups need neither a
  //! std::vector nor a std::variant to be built at every call.
  struct EvalArg {
    enum class Kind : unsigned char {Real, Integer, String};
    Kind kind;
    double as_real = 0.; // Real: the value; Integer: the same value, widened
    int64_t as_int = 0;
    std::string_view as_str;
  };
}

class Variable {
  public:
    enum class VarType {string, integer, real};
    typedef std::variant<int64_t, double, std::string> Type;

    Variable(const JSONObject& json);
    Variable(const std::string& name, const std::string& description, VarType type) :
      name_(name), description_(description), type_(type) {};
    std::string name() const { return name_; };
    std::string description() const { return description_; };
    VarType type() const { return type_; };
    std::string typeStr() const;
    void validate(const Type& t) const;
    // same checks as validate(const Type&), on a positional (varargs) evaluation argument
    void validate(const detail::EvalArg& t) const;

    static Variable from_string(const char * data);

  private:
    std::string name_;
    std::string description_;
    VarType type_;
};

namespace detail {
  //! Convert a C++ value into an EvalArg: floating-point types map to Real, integral types to
  //! Integer, anything convertible to std::string_view maps to String, and Variable::Type is
  //! mapped to its held alternative.
  template <typename T>
  inline EvalArg evalArg(const T& value) {
    using D = std::decay_t<T>;
    if constexpr ( std::is_same_v<D, Variable::Type> ) {
      return std::visit([](const auto& v) { return evalArg(v); }, value);
    } else if constexpr ( std::is_integral_v<D> ) {
      return EvalArg{EvalArg::Kind::Integer, static_cast<double>(value), static_cast<int64_t>(value), {}};
    } else if constexpr ( std::is_floating_point_v<D> ) {
      return EvalArg{EvalArg::Kind::Real, static_cast<double>(value), 0, {}};
    } else if constexpr ( std::is_convertible_v<const T&, std::string_view> ) {
      return EvalArg{EvalArg::Kind::String, 0., 0, std::string_view(value)};
    } else {
      static_assert(sizeof(T) == 0, "unsupported argument type for Correction::evaluate(...): use a number, a string or a Variable::Type");
      return EvalArg{};
    }
  }

  //! Inverse of evalArg(): build a Variable::Type out of a positional evaluation argument.
  //! Defined out-of-line in the library, like all the assertArgs/evaluation checks below, so that
  //! ROOT/cling JIT-compiled code (e.g. the python bindings) only calls into the compiled code.
  Variable::Type toVariableType(const EvalArg& arg);
}

class Formula;
class FormulaRef;
class Transform;
class HashPRNG;
class LWTNN;
class Binning;
class MultiBinning;
class Category;
typedef std::variant<double, Formula, FormulaRef, Transform, HashPRNG, LWTNN, Binning, MultiBinning, Category> Content;
class Correction;

class FormulaAst {
  public:
    enum class ParserType {TFormula, numexpr};
    enum class NodeType {
      Literal,
      Variable,
      Parameter,
      Unary,
      Binary,
    };
    enum class BinaryOp {
      LogicalOr,
      LogicalAnd,
      Equal,
      NotEqual,
      Greater,
      Less,
      GreaterEq,
      LessEq,
      Minus,
      Plus,
      Div,
      Times,
      Pow,
      Atan2,
      Max,
      Min
    };
    enum class UnaryOp {
      Negative,
      Log,
      Log10,
      Exp,
      Erf,
      Sqrt,
      Abs,
      Cos,
      Sin,
      Tan,
      Acos,
      Asin,
      Atan,
      Cosh,
      Sinh,
      Tanh,
      Acosh,
      Asinh,
      Atanh
    };
    using NodeData = std::variant<
      std::monostate,
      double, // literal/parameter
      size_t, // parameter/variable index
      UnaryOp,
      BinaryOp
    >;
    // TODO: try std::unique_ptr<const Ast> child1, child2 or std::array
    using Children = std::vector<FormulaAst>;

    static FormulaAst parse(
        ParserType type,
        const std::string_view expression,
        const std::vector<double>& params,
        const std::vector<size_t>& variableIdx,
        bool bind_parameters
        );

    FormulaAst(NodeType nodetype, NodeData data, Children children) :
      nodetype_(nodetype), data_(data), children_(children) {};
    const NodeType &nodetype() const { return nodetype_; }
    const NodeData &data() const { return data_; }
    const Children& children() const { return children_; }
    double evaluate(const std::vector<Variable::Type>& variables, const std::vector<double>& parameters) const;

  private:
    NodeType nodetype_;
    NodeData data_;
    Children children_;
};

class Formula {
  public:
    typedef std::shared_ptr<const Formula> Ref;
    // optional JIT-compiled evaluator: reads free vars from v[slot], params from p[idx]
    using JitFn = double (*)(const double *, const double *);

    Formula(const JSONObject& json, const Correction& context, bool generic = false);
    Formula(const JSONObject& json, const std::vector<Variable>& inputs, bool generic = false);
    // deep copy (the AST is owned): needed so that Content trees can be copied when binding inputs
    Formula(const Formula& other);
    Formula& operator=(const Formula& other);
    std::string expression() const { return expression_; };
    const FormulaAst &ast() const { return *ast_; };
    // true when a compiled evaluator is used instead of the AST tree-walk
    bool hasJit() const { return jit_fn_ != nullptr; };
    double evaluate(const std::vector<Variable::Type>& values) const;
    double evaluate(const std::vector<Variable::Type>& values, const std::vector<double>& parameters) const;

    static Ref from_string(const char * data, std::vector<Variable>& inputs);

  private:
    std::string expression_;
    FormulaAst::ParserType type_;
    std::unique_ptr<FormulaAst> ast_;
    bool generic_;
    JitFn jit_fn_{nullptr};              // native code for ast_ (nullptr -> use ast_)
    std::vector<std::size_t> jit_vars_;   // slot -> absolute input index into values[]
    std::vector<double> params_;         // parameter values passed to the JIT fn (non-generic formulas)
};

class FormulaRef {
  public:
    FormulaRef(const JSONObject& json, const Correction& context);
    double evaluate(const std::vector<Variable::Type>& values) const;
    const Formula& formula() const { return *formula_; };

  private:
    Formula::Ref formula_;
    std::vector<double> parameters_;
};

class Transform {
  public:
    Transform(const JSONObject& json, const Correction& context);
    double evaluate(const std::vector<Variable::Type>& values) const;

  private:
    friend class Correction;
    size_t variableIdx_;
    std::shared_ptr<const Content> rule_;
    std::shared_ptr<const Content> content_;
};

class HashPRNG {
  public:
    HashPRNG(const JSONObject& json, const Correction& context);
    double evaluate(const std::vector<Variable::Type>& values) const;

  private:
    friend class Correction;
    enum class Distribution { stdflat, stdnormal, normal };
    std::vector<size_t> variablesIdx_;
    Distribution dist_;
};

// Forward declaration (opaque outside correctionlib source)
namespace detail {
  class LWTNNEvaluationContext;
}

class LWTNN {
  public:
    LWTNN(const JSONObject& json, const Correction& context);
    double evaluate(const std::vector<Variable::Type>& values) const;

    // this variant is in a separate source file, so move/delete needs to be explicit
    // TODO: eventually break all the Content variants into separate source files
    ~LWTNN();
    LWTNN(LWTNN&&);
    LWTNN& operator=(LWTNN&&);
    // the model is shared, so copies are cheap and shallow
    LWTNN(const LWTNN&);
    LWTNN& operator=(const LWTNN&);

  private:
    std::shared_ptr<const detail::LWTNNEvaluationContext> model_;
};

namespace detail {
  // common internal for Binning and MultiBinning
  enum class FlowBehavior {value, clamp, error, wrap};

  using NonUniformBins = std::vector<double>;

  struct UniformBins {
    std::size_t n; // number of bins
    double low; // lower edge of first bin
    double high; // upper edge of last bin
  };

  using EdgesType = std::variant<UniformBins, NonUniformBins>;
}

class Binning {
  public:
    Binning(const JSONObject& json, const Correction& context);
    double evaluate(const std::vector<Variable::Type>& values) const;

  private:
    friend class Correction;
    // (bind/rbind prototype) content node for the given value of the binning input
    const Content* childAt(const Variable::Type& value) const;

    detail::EdgesType bins_; // bin edges
    // bin contents: contents_[i] is the value corresponding to bins_[i+1].
    // the default value is at contents_[0]
    std::vector<Content> contents_;
    size_t variableIdx_;
    detail::FlowBehavior flow_;
};

namespace detail {
  struct MultiBinningAxis {
    size_t variableIdx;
    size_t stride;
    detail::EdgesType bins;
  };
}

class MultiBinning {
  public:
    MultiBinning(const JSONObject& json, const Correction& context);
    size_t ndimensions() const { return axes_.size(); };
    double evaluate(const std::vector<Variable::Type>& values) const;

  private:
    friend class Correction;
    size_t nbins(size_t dimension) const;

    std::vector<detail::MultiBinningAxis> axes_;
    std::vector<Content> content_;
    detail::FlowBehavior flow_;
};

class Category {
  public:
    Category(const JSONObject& json, const Correction& context);
    double evaluate(const std::vector<Variable::Type>& values) const;

  private:
    friend class Correction;
    // (bind/rbind prototype) content node for the given value of the category input
    const Content* childAt(const Variable::Type& value) const;
    // same lookup for a positional (varargs) evaluation argument
    const Content* childAt(const detail::EvalArg& value, std::size_t argpos) const;

    // transparent comparators so that positional evaluation can look up string keys
    // with a std::string_view, without building a temporary std::string
    typedef std::map<int64_t, Content, std::less<>> IntMap;
    typedef std::map<std::string, Content, std::less<>> StrMap;
    std::variant<IntMap, StrMap> map_;
    std::shared_ptr<const Content> default_;
    size_t variableIdx_;
};

class Correction {
  public:
    typedef std::shared_ptr<const Correction> Ref;

    Correction(const JSONObject& json);
    std::string name() const { return name_; };
    std::string description() const { return description_; };
    int version() const { return version_; };
    const std::vector<Variable>& inputs() const { return inputs_; };
    Formula::Ref formula_ref(size_t idx) const { return formula_refs_.at(idx); };
    const Variable& output() const { return output_; };
    double evaluate(const std::vector<Variable::Type>& values) const;
    /**
     * @brief Positional overload: evaluate passing one value per input as separate arguments.
     *
     * Accepts exactly the same value types as evaluate(values): real inputs take floating-point
     * arguments, integer inputs take integral arguments, string inputs take std::string /
     * std::string_view / const char*. No std::vector<std::variant<...>> is built, so this is the
     * fastest way to evaluate simple corrections (e.g. evaluate(pt, eta, "nominal")).
     *
     * The arguments must follow the declared input order, and the evaluation tree must consume the
     * inputs in that same order (the usual case for category/binning trees); otherwise a
     * std::runtime_error is thrown. Only "simple" evaluation trees are supported: categories,
     * binnings, multibinnings and constant values. Corrections containing formulas, transforms,
     * hashprng or lwtnn nodes must be evaluated with evaluate(values).
     *
     * Also works on corrections returned by bind()/rbind(), where the fixed inputs are simply
     * omitted from the argument list.
     */
    template <typename... Args>
    double evaluate(const Args&... args) const {
      std::array<detail::EvalArg, sizeof...(Args)> eargs{detail::evalArg(args)...};
      return evaluate_args(eargs.data(), eargs.size());
    }
    // evaluate without checking the number and types of values against inputs()
    double evaluate_unchecked(const std::vector<Variable::Type>& values) const;
    /**
     * @brief Unchecked positional overload: like evaluate(args...), but without the per-argument
     * type validation and without the positional-consistency checks, for hot loops whose input
     * schema was validated once (e.g. at configuration time). Same node support as evaluate(args...).
     */
    template <typename... Args>
    double evaluate_unchecked(const Args&... args) const {
      std::array<detail::EvalArg, sizeof...(Args)> eargs{detail::evalArg(args)...};
      return evaluate_unchecked_args(eargs.data(), eargs.size());
    }
    // pre-packed backend for the variadic evaluate_unchecked()
    double evaluate_unchecked_args(const detail::EvalArg* args, std::size_t nargs) const;

    /**
     * @brief Fix the value of the first input, returning a correction for the remaining inputs.
     *
     * If the first evaluation node is a Category or a Binning consuming the first input, the node is
     * resolved once and the returned correction evaluates directly the descendant node for the given
     * value, without any further lookup on the first input (e.g. without string map lookups when the
     * first input is a string label). Otherwise a std::runtime_error is thrown.
     *
     * The returned pointer is owned by this correction (it is allocated on the first call for a given
     * value and then cached) and stays valid as long as this correction is alive. The bound value is
     * validated against the input type. The bound input must not be consumed elsewhere in the tree
     * except by the bound node (formulas or hashprng using it cause an exception).
     */
    const Correction* bind(const Variable::Type& value) const;
    /**
     * @brief Fix several leading inputs at once: bind(v0, v1, ...) is the same as bind(v0)->bind(v1)->...
     *
     * Each argument resolves one more node of the evaluation tree (a category or binning on the
     * current first free input) exactly as bind(value) does, with value types checked as in
     * evaluate(). The result is the same cached correction pointer that the chained bind() calls
     * would return, valid as long as this correction is alive. With no arguments it returns this.
     */
    template <typename... Args>
    const Correction* bind(const Args&... args) const {
      const Correction* out = this;
      ((out = out->bind(detail::toVariableType(detail::evalArg(args)))), ...);
      return out;
    }
    /**
     * @brief Check the input names and types at setup time, for safer initialization:
     *   static Correction::Ref foo = loadCorrection(...)->assertArgs("pt", 'D', "eta", 'D', "type", 'S')->rbind("nominal");
     *
     * Expects one (name, type) pair per input, in declaration order. Type codes: 'D' = real,
     * 'I' = int, 'S' = string (lower case is accepted too). Throws std::runtime_error if the
     * correction does not have exactly those inputs, with those names and types, in that order.
     * Returns this, so the check can be chained with bind/rbind/evaluate; note that a chain ending
     * with bind() returns a pointer owned by this correction, while rbind() returns a
     * self-contained reference.
     */
    template <typename... Args>
    const Correction* assertArgs(const Args&... args) const {
      static_assert(sizeof...(Args) % 2 == 0, "Correction::assertArgs expects (name, type) pairs");
      // only the argument marshalling happens here: all the checks are implemented out-of-line
      // in the library (assert_args), so they are not JIT-compiled when the corrections are used
      // through the ROOT python bindings
      std::array<detail::EvalArg, sizeof...(Args)> eargs{detail::evalArg(args)...};
      assert_args(eargs.data(), eargs.size());
      return this;
    }
    /**
     * @brief Same as bind(), but fixing the value of the *last* input instead of the first one.
     *
     * Since the fixed input is consumed at the bottom of the evaluation tree (e.g. the "scale_factors"
     * label category at the end of the muon SF inputs), the tree has to be rebuilt with the node for
     * the given value spliced out, so (unlike bind) each call creates and returns a new correction.
     */
    Ref rbind(const Variable::Type& value) const;

  private:
    // build a bound view of `source` with the given input slots fixed and the already-pruned data
    Correction(const Correction& source, std::vector<std::optional<Variable::Type>> fixed, Content data);
    // (bind/rbind prototype) helpers
    static Content pruneContent(const Content& node, size_t targetIdx, const Variable::Type& value);
    // positional (varargs) evaluation: backend of the variadic evaluate() overload
    double evaluate_args(const detail::EvalArg* args, std::size_t nargs) const;
    // walks the evaluation tree, consuming the arguments positionally: a category or binning
    // takes one argument (2 for each multibinning dimension) and delegates the rest to its
    // daughter, a constant value ends the recursion, anything else throws
    double evaluate_args_node(const Content& node, const detail::EvalArg* args, std::size_t nargs, std::size_t& consumed, bool checked = true) const;
    // absolute input index of the pos-th free input (the identity for unbound corrections)
    std::size_t freeIndexAt(std::size_t pos) const { return fixed_.empty() ? pos : freeIdx_.at(pos); }
    // positional input checks (see assertArgs): implemented out-of-line in the library,
    // so that the checks are not JIT-compiled together with the header-only template
    void assert_args(const detail::EvalArg* args, std::size_t nargs) const;
    size_t firstFreeIndex() const;
    size_t lastFreeIndex() const;
    std::vector<std::optional<Variable::Type>> boundSlots() const;

    std::string name_;
    std::string description_;
    int version_;
    std::vector<Variable> inputs_;  // for bound corrections, only the free inputs
    Variable output_;
    std::vector<Formula::Ref> formula_refs_;
    Content data_;
    // bound corrections (see bind/rbind): fixed input slots, in the original input ordering
    std::vector<Variable> fullInputs_;
    std::vector<std::optional<Variable::Type>> fixed_;  // empty for unbound corrections
    std::vector<std::size_t> freeIdx_;  // bound corrections: absolute input indices of the free inputs, in order
    mutable std::map<Variable::Type, Correction::Ref> bindCache_;
    mutable std::mutex bindMutex_;
};

typedef Correction::Ref CorrectionPtr; // deprecated
class CorrectionSet;

class CompoundCorrection {
  public:
    typedef std::shared_ptr<const CompoundCorrection> Ref;

    CompoundCorrection(const JSONObject& json, const CorrectionSet& context);
    std::string name() const { return name_; };
    std::string description() const { return description_; };
    const std::vector<Variable>& inputs() const { return inputs_; };
    size_t input_index(const std::string_view name) const;
    const Variable& output() const { return output_; };
    double evaluate(const std::vector<Variable::Type>& values) const;
    // evaluate without checking the number and types of values against inputs()
    double evaluate_unchecked(const std::vector<Variable::Type>& values) const;
    // unchecked positional variants (see Correction::evaluate_unchecked)
    template <typename... Args>
    double evaluate_unchecked(const Args&... args) const {
      std::array<detail::EvalArg, sizeof...(Args)> eargs{detail::evalArg(args)...};
      return evaluate_unchecked_args(eargs.data(), eargs.size());
    }
    double evaluate_unchecked_args(const detail::EvalArg* args, std::size_t nargs) const;

  private:
    enum class UpdateOp {Add, Multiply, Divide, Last};

    std::string name_;
    std::string description_;
    std::vector<Variable> inputs_;
    Variable output_;
    std::vector<size_t> inputs_update_;
    UpdateOp input_op_;
    UpdateOp output_op_;
    std::vector<std::tuple<std::vector<size_t>, Correction::Ref>> stack_;
};

class CorrectionSet {
  public:
    static std::unique_ptr<CorrectionSet> from_file(const std::string& fn);
    static std::unique_ptr<CorrectionSet> from_string(const char * data);

    CorrectionSet(const JSONObject& json);
    bool validate();
    int schema_version() const { return schema_version_; };
    std::string description() const { return description_; };
    auto size() const { return corrections_.size(); };
    auto begin() const { return corrections_.cbegin(); };
    auto end() const { return corrections_.cend(); };
    Correction::Ref at(const std::string& key) const { return corrections_.at(key); };
    Correction::Ref operator[](const std::string& key) const { return at(key); };
    const auto& compound() const { return compoundcorrections_; };

  private:
    int schema_version_;
    std::map<std::string, Correction::Ref> corrections_;
    std::map<std::string, CompoundCorrection::Ref> compoundcorrections_;
    std::string description_;
};

} // namespace correction

#endif // CORRECTION_H
